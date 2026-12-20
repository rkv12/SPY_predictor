"""
S&P 500 next-day predictor: magnitude ("3% move") and direction (up/down).

Two independent binary targets, both defined using only information
available at the close of day T to predict day T+1:
  - target_bigmove: |next day's close-to-close return| >= 3%
  - target_dir    : next day's close-to-close return > 0

Both are backtested walk-forward (expanding window, no look-ahead) over
~40 years of daily data pulled from Yahoo Finance.

Data source: Yahoo Finance via the `yfinance` package (ticker ^GSPC).

IMPORTANT on accuracy expectations for target_dir: daily direction of a
major equity index is close to a random walk. Honest out-of-sample
accuracy for a leakage-free model is expected in the ~50-56% range, not
90%+. If you ever see >90% out-of-sample daily-direction accuracy, treat
it as a bug (data leakage / look-ahead) rather than a working strategy -
see the printed comparison against the "always predict up" baseline,
which itself is hard to beat by a wide margin.
"""

import os

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

THRESHOLD = 0.03          # 3% move
LOOKBACK_YEARS = 40
MIN_TRAIN_DAYS = 252 * 5  # need 5y of history before first prediction
STEP = 63                 # refit quarterly (~63 trading days) instead of daily, for speed
RF_N_JOBS = -1            # use all CPU cores for Random Forest (deterministic, doesn't affect predictions)

CACHE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sp500_data_cache.csv")
CACHE_MAX_AGE_DAYS = 4    # covers weekends/holidays; re-downloads once the cache is truly stale


def _make_rf(random_state=42):
    return RandomForestClassifier(
        n_estimators=300, max_depth=6, class_weight="balanced",
        random_state=random_state, n_jobs=RF_N_JOBS,
    )


def download_data(years=LOOKBACK_YEARS, cache_path=CACHE_PATH):
    end = pd.Timestamp.today().normalize()
    start = end - pd.DateOffset(years=years + 1)  # +1 buffer for feature warmup

    cached = None
    if os.path.exists(cache_path):
        try:
            cached = pd.read_csv(cache_path, index_col=0, parse_dates=True)
        except Exception:
            cached = None
        if cached is not None and (cached.empty or cached.index.min() > start):
            cached = None  # doesn't cover the needed range -> full download

    def _fetch(s):
        # yfinance's `end` is exclusive, so pass tomorrow's date to include today's own close.
        d = yf.download("^GSPC", start=s.date(), end=(end + pd.Timedelta(days=1)).date(),
                        auto_adjust=True, progress=False)
        if isinstance(d.columns, pd.MultiIndex):
            d.columns = d.columns.get_level_values(0)
        return d

    if cached is not None:
        # Delta update: re-fetch from the last cached day (it may have been a partial
        # session) and append only the new rows; newer data overrides the old row.
        new = _fetch(cached.index.max())
        if new.empty:
            return cached  # nothing new (weekend/holiday) or fetch failed -> use cache
        df = pd.concat([cached[cached.index < new.index.min()], new])
    else:
        df = _fetch(start)
        if df.empty:
            raise RuntimeError("No data returned from Yahoo Finance for ^GSPC")
    df.to_csv(cache_path)
    return df


def build_features(df):
    out = pd.DataFrame(index=df.index)
    ret = df["Close"].pct_change()

    out["ret_1"] = ret
    out["ret_2"] = df["Close"].pct_change(2)
    out["ret_5"] = df["Close"].pct_change(5)
    out["ret_10"] = df["Close"].pct_change(10)

    out["vol_5"] = ret.rolling(5).std()
    out["vol_10"] = ret.rolling(10).std()
    out["vol_20"] = ret.rolling(20).std()

    out["range_pct"] = (df["High"] - df["Low"]) / df["Close"]
    out["gap_pct"] = (df["Open"] - df["Close"].shift(1)) / df["Close"].shift(1)

    sma20 = df["Close"].rolling(20).mean()
    sma50 = df["Close"].rolling(50).mean()
    out["dist_sma20"] = (df["Close"] - sma20) / sma20
    out["dist_sma50"] = (df["Close"] - sma50) / sma50

    # RSI(14)
    delta = df["Close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    out["rsi_14"] = 100 - (100 / (1 + rs))

    vol_chg = df["Volume"].pct_change()
    out["vol_chg"] = vol_chg.replace([np.inf, -np.inf], np.nan)

    # Targets, both NaN for the most recent row since tomorrow hasn't happened yet.
    next_ret = ret.shift(-1)
    out["target_bigmove"] = (next_ret.abs() >= THRESHOLD).astype(int)
    out["target_dir"] = (next_ret > 0).astype(int)
    for col in ("target_bigmove", "target_dir"):
        out.loc[next_ret.isna(), col] = np.nan
    out["next_ret"] = next_ret  # kept for diagnostics, not used as a feature

    return out


TARGET_COLS = ("target_bigmove", "target_dir", "next_ret")


def split_labeled_and_live(feat):
    """Split into (labeled rows usable for training/backtest, latest unlabeled row for a live prediction)."""
    feature_cols = [c for c in feat.columns if c not in TARGET_COLS]
    live_row = feat.iloc[[-1]] if feat.iloc[-1][feature_cols].notna().all() else None
    labeled = feat.dropna()
    return labeled, live_row


def predict_live(labeled, live_row, target_col, model_name="rf"):
    feature_cols = [c for c in labeled.columns if c not in TARGET_COLS]
    X_train, y_train = labeled[feature_cols].values, labeled[target_col].values

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)

    if model_name == "logreg":
        clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    else:
        clf = _make_rf()

    clf.fit(X_train_s, y_train)
    X_live_s = scaler.transform(live_row[feature_cols].values)
    prob = clf.predict_proba(X_live_s)[0, 1]
    return prob


def walk_forward_backtest(feat, target_col, model_name="logreg"):
    feature_cols = [c for c in feat.columns if c not in TARGET_COLS]
    X = feat[feature_cols].values
    y = feat[target_col].values
    dates = feat.index

    preds, probs, actuals, pred_dates = [], [], [], []

    n = len(feat)
    i = MIN_TRAIN_DAYS
    while i < n:
        train_end = i
        test_end = min(i + STEP, n)

        X_train, y_train = X[:train_end], y[:train_end]
        X_test, y_test = X[train_end:test_end], y[train_end:test_end]

        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)

        if model_name == "logreg":
            clf = LogisticRegression(max_iter=1000, class_weight="balanced")
        elif model_name == "rf":
            clf = _make_rf()
        else:
            raise ValueError(model_name)

        clf.fit(X_train_s, y_train)
        p = clf.predict_proba(X_test_s)[:, 1]
        pred = (p >= 0.5).astype(int)

        preds.extend(pred)
        probs.extend(p)
        actuals.extend(y_test)
        pred_dates.extend(dates[train_end:test_end])

        i += STEP

    results = pd.DataFrame({
        "date": pred_dates,
        "prob_positive": probs,
        "predicted": preds,
        "actual": actuals,
    }).set_index("date")
    return results


def evaluate(results, label, positive_meaning, negative_meaning):
    y_true = results["actual"]
    y_pred = results["predicted"]
    y_prob = results["prob_positive"]

    base_rate = y_true.mean()  # frequency of the positive class

    print(f"\n=== {label} ===")
    print(f"Predictions made          : {len(results):,}")
    print(f"Date range                : {results.index.min().date()} -> {results.index.max().date()}")
    print(f"Actual '{positive_meaning}' frequency: {base_rate:.3%}")
    print(f"Accuracy                  : {accuracy_score(y_true, y_pred):.3%}")
    print(f"Precision (class=1)       : {precision_score(y_true, y_pred, zero_division=0):.3%}")
    print(f"Recall (class=1)          : {recall_score(y_true, y_pred, zero_division=0):.3%}")
    print(f"F1 (class=1)              : {f1_score(y_true, y_pred, zero_division=0):.3%}")
    try:
        print(f"ROC AUC                   : {roc_auc_score(y_true, y_prob):.3f}")
    except ValueError:
        print("ROC AUC                   : n/a (single class in window)")

    # Majority-class baseline for direct comparison - the bar the model must clear
    # to be adding any real information rather than just reflecting base rates.
    majority_label = negative_meaning if base_rate < 0.5 else positive_meaning
    majority_pred = np.zeros(len(y_true)) if base_rate < 0.5 else np.ones(len(y_true))
    print(f"Baseline accuracy (always predict '{majority_label}'): "
          f"{accuracy_score(y_true, majority_pred):.3%}")


TASKS = {
    "target_bigmove": dict(
        label=f"|next-day return| >= {THRESHOLD:.0%}",
        positive_meaning="3%+ move", negative_meaning="no 3% move",
    ),
    "target_dir": dict(
        label="next-day return > 0 (up)",
        positive_meaning="up day", negative_meaning="down day",
    ),
}


def main():
    print("Downloading ^GSPC data from Yahoo Finance...")
    df = download_data()
    print(f"Downloaded {len(df):,} rows, {df.index.min().date()} -> {df.index.max().date()}")

    feat = build_features(df)
    labeled, live_row = split_labeled_and_live(feat)
    print(f"Labeled feature rows (used for training/backtest): {len(labeled):,}")

    for target_col, meta in TASKS.items():
        print(f"\n{'#' * 70}\nTARGET: {meta['label']}\n{'#' * 70}")
        for model_name in ("logreg", "rf"):
            results = walk_forward_backtest(labeled, target_col, model_name=model_name)
            evaluate(
                results,
                label=f"Walk-forward backtest ({model_name}), predicting {meta['label']}",
                positive_meaning=meta["positive_meaning"],
                negative_meaning=meta["negative_meaning"],
            )
            out_path = f"backtest_results_{target_col}_{model_name}.csv"
            results.to_csv(out_path)
            print(f"Saved detailed predictions to {out_path}")

    if live_row is not None:
        as_of = live_row.index[0].date()
        print(f"\n=== Live prediction (as of close on {as_of}) ===")
        for target_col, meta in TASKS.items():
            for model_name in ("logreg", "rf"):
                prob = predict_live(labeled, live_row, target_col, model_name=model_name)
                print(f"[{meta['label']:35s}] {model_name:8s}: P({meta['positive_meaning']}) = {prob:.1%}")
    else:
        print("\nLive prediction skipped: latest row has missing feature values (holiday/data lag).")


if __name__ == "__main__":
    main()
