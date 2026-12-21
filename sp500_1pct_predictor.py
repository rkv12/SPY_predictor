"""
S&P 500 next-day predictor: magnitude ("3% move", "2% move") and direction (up/down).

Three independent binary targets, all defined using only information
available at the close of day T to predict day T+1:
  - target_bigmove: |next day's close-to-close return| >= 3%  (headline signal)
  - target_move2  : |next day's close-to-close return| >= 2%  (LogReg only; ~3x more
                    events than 3%, so live results can be checked much sooner)
  - target_dir    : next day's close-to-close return > 0

All are backtested walk-forward (expanding window, no look-ahead) over
~40 years of daily data pulled from Yahoo Finance.

Data source: Yahoo Finance via the `yfinance` package (tickers ^GSPC and ^VIX).
VIX (implied volatility) history starts in 1990, so feature rows start there.

For the rare 3% and 2% move targets, Logistic Regression's alert threshold is tuned
inside each training window (see tune_threshold) instead of a fixed 0.5:
class_weight="balanced" inflates probabilities, and at 0.5 the model raised
~7x more alerts than there were 3% days.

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
THRESHOLD_2 = 0.02        # 2% move (secondary magnitude target)
LOOKBACK_YEARS = 40
MIN_TRAIN_DAYS = 252 * 5  # need 5y of history before first prediction
STEP = 63                 # refit quarterly (~63 trading days) instead of daily, for speed
RF_N_JOBS = -1            # use all CPU cores for Random Forest (deterministic, doesn't affect predictions)

_HERE = os.path.dirname(os.path.abspath(__file__))
CACHE_PATH = os.path.join(_HERE, "sp500_data_cache.csv")
VIX_CACHE_PATH = os.path.join(_HERE, "vix_data_cache.csv")
TUNE_HOLDOUT_FRAC = 0.25  # last 25% of each training window picks the alert threshold
TUNED_TARGETS = ("target_bigmove", "target_move2")  # rare targets: tune threshold; direction is ~50/50 so 0.5 is fine
HEALTH_RECENT_DAYS = 252      # "recent" window for the model-health check (~12 months)
HEALTH_REFERENCE_DAYS = 2520  # compared with the ~10 years before it
HEALTH_MIN_COUNT = 3          # fewer events/alerts than this in the recent window is too few to judge
CACHE_MAX_AGE_DAYS = 4    # covers weekends/holidays; re-downloads once the cache is truly stale


def _make_rf(random_state=42):
    return RandomForestClassifier(
        n_estimators=300, max_depth=6, class_weight="balanced",
        random_state=random_state, n_jobs=RF_N_JOBS,
    )


def download_data(years=LOOKBACK_YEARS, cache_path=CACHE_PATH, ticker="^GSPC"):
    end = pd.Timestamp.today().normalize()
    start = end - pd.DateOffset(years=years + 1)  # +1 buffer for feature warmup

    cached = None
    if os.path.exists(cache_path):
        try:
            cached = pd.read_csv(cache_path, index_col=0, parse_dates=True)
        except Exception:
            cached = None
        # VIX only exists from 1990, so allow its cache to start up to ~5 years after `start`.
        if cached is not None and (cached.empty or cached.index.min() > start + pd.DateOffset(years=6)):
            cached = None  # doesn't cover the needed range -> full download

    def _fetch(s):
        # yfinance's `end` is exclusive, so pass tomorrow's date to include today's own close.
        d = yf.download(ticker, start=s.date(), end=(end + pd.Timedelta(days=1)).date(),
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
            raise RuntimeError(f"No data returned from Yahoo Finance for {ticker}")
    df.to_csv(cache_path)
    return df


def build_features(df, vix=None):
    """`vix`: optional ^VIX OHLC frame; its features are added when given."""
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

    if vix is not None:
        # Implied volatility: the market's own forecast of upcoming variance.
        v = vix["Close"].reindex(df.index).ffill(limit=3)
        out["vix"] = v
        out["vix_chg_1"] = v.pct_change()
        out["vix_chg_5"] = v.pct_change(5)
        out["vix_vs_sma20"] = v / v.rolling(20).mean() - 1
        out["vix_minus_rv20"] = v / 100 / np.sqrt(252) - out["vol_20"]  # implied minus realized, daily units

    # Targets, both NaN for the most recent row since tomorrow hasn't happened yet.
    next_ret = ret.shift(-1)
    out["target_bigmove"] = (next_ret.abs() >= THRESHOLD).astype(int)
    out["target_move2"] = (next_ret.abs() >= THRESHOLD_2).astype(int)
    out["target_dir"] = (next_ret > 0).astype(int)
    for col in ("target_bigmove", "target_move2", "target_dir"):
        out.loc[next_ret.isna(), col] = np.nan
    out["next_ret"] = next_ret  # kept for diagnostics, not used as a feature

    return out


TARGET_COLS = ("target_bigmove", "target_move2", "target_dir", "next_ret")


def split_labeled_and_live(feat):
    """Split into (labeled rows usable for training/backtest, latest unlabeled row for a live prediction)."""
    feature_cols = [c for c in feat.columns if c not in TARGET_COLS]
    live_row = feat.iloc[[-1]] if feat.iloc[-1][feature_cols].notna().all() else None
    labeled = feat.dropna()
    return labeled, live_row


def _make_model(model_name):
    if model_name == "logreg":
        return LogisticRegression(max_iter=2000, class_weight="balanced")
    if model_name == "rf":
        return _make_rf()
    raise ValueError(model_name)


def _fit_predict(model_name, X_train, y_train, X_test):
    scaler = StandardScaler()
    clf = _make_model(model_name).fit(scaler.fit_transform(X_train), y_train)
    return clf.predict_proba(scaler.transform(X_test))[:, 1]


def uses_tuned_threshold(target_col, model_name):
    # RF is left at 0.5: tuning doubles its fits and the full backtest would take ~45 min.
    return target_col in TUNED_TARGETS and model_name == "logreg"


def tune_threshold(model_name, X_train, y_train, default=0.5):
    """Pick the F1-maximising alert threshold using only training data.

    Fit on the first 75% of the training window, score the last 25%, and choose
    the probability cut-off with the best F1 there. Nothing after the training
    window is touched, so the backtest stays free of look-ahead.
    """
    k = int(len(X_train) * (1 - TUNE_HOLDOUT_FRAC))
    if y_train[k:].sum() < 3:
        return default  # too few events in the holdout to tune on
    p = _fit_predict(model_name, X_train[:k], y_train[:k], X_train[k:])
    grid = np.quantile(p, np.linspace(0.5, 0.995, 100))
    f1s = [f1_score(y_train[k:], p >= t, zero_division=0) for t in grid]
    return float(grid[int(np.argmax(f1s))])


def predict_live(labeled, live_row, target_col, model_name="rf"):
    """Return (probability, alert threshold) for the live row."""
    feature_cols = [c for c in labeled.columns if c not in TARGET_COLS]
    X_train, y_train = labeled[feature_cols].values, labeled[target_col].values
    prob = _fit_predict(model_name, X_train, y_train, live_row[feature_cols].values)[0]
    thr = tune_threshold(model_name, X_train, y_train) if uses_tuned_threshold(target_col, model_name) else 0.5
    return prob, thr


def walk_forward_backtest(feat, target_col, model_name="logreg"):
    feature_cols = [c for c in feat.columns if c not in TARGET_COLS]
    X = feat[feature_cols].values
    y = feat[target_col].values
    dates = feat.index

    tune = uses_tuned_threshold(target_col, model_name)

    preds, probs, actuals, pred_dates, thresholds = [], [], [], [], []

    n = len(feat)
    i = MIN_TRAIN_DAYS
    thr = 0.5
    while i < n:
        train_end = i
        test_end = min(i + STEP, n)

        X_train, y_train = X[:train_end], y[:train_end]
        y_test = y[train_end:test_end]

        p = _fit_predict(model_name, X_train, y_train, X[train_end:test_end])
        if tune:
            thr = tune_threshold(model_name, X_train, y_train, default=thr)
        pred = (p >= thr).astype(int)

        preds.extend(pred)
        probs.extend(p)
        actuals.extend(y_test)
        pred_dates.extend(dates[train_end:test_end])
        thresholds.extend([thr] * len(p))

        i += STEP

    results = pd.DataFrame({
        "date": pred_dates,
        "prob_positive": probs,
        "predicted": preds,
        "actual": actuals,
        "threshold": thresholds,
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


def _alert_stats(results):
    events = int(results["actual"].sum())
    alerts = int(results["predicted"].sum())
    hits = int(((results["actual"] == 1) & (results["predicted"] == 1)).sum())
    return dict(
        events=events, alerts=alerts, hits=hits,
        precision=hits / alerts if alerts else float("nan"),
        recall=hits / events if events else float("nan"),
    )


def model_health(results):
    """Compare the last ~12 months of out-of-sample alerts with the ~10 years before.

    Returns (status, reason, recent_stats, reference_stats). status is "OK" or "CHECK".
    CHECK means precision or recall fell below half its reference level, judged only
    when the recent window has at least HEALTH_MIN_COUNT alerts / events.
    """
    recent = results.iloc[-HEALTH_RECENT_DAYS:]
    reference = results.iloc[-(HEALTH_RECENT_DAYS + HEALTH_REFERENCE_DAYS):-HEALTH_RECENT_DAYS]
    r, ref = _alert_stats(recent), _alert_stats(reference)

    problems = []
    if r["alerts"] >= HEALTH_MIN_COUNT and r["precision"] < 0.5 * ref["precision"]:
        problems.append(f"only {r['hits']} of {r['alerts']} alerts were right "
                        f"({r['precision']:.0%} vs {ref['precision']:.0%} before)")
    if r["events"] >= HEALTH_MIN_COUNT and r["recall"] < 0.5 * ref["recall"]:
        problems.append(f"caught only {r['hits']} of {r['events']} 3% moves "
                        f"({r['recall']:.0%} vs {ref['recall']:.0%} before)")
    if problems:
        return "CHECK", "; ".join(problems), r, ref
    if r["alerts"] < HEALTH_MIN_COUNT and r["events"] < HEALTH_MIN_COUNT:
        return "OK", "too few alerts and 3% moves in the last 12 months to judge", r, ref
    return "OK", "precision and recall within range of the previous 10 years", r, ref


def print_model_health(results, model_name):
    status, reason, r, ref = model_health(results)
    start, end = results.index[-HEALTH_RECENT_DAYS].date(), results.index[-1].date()
    print(f"\n=== Model health: 3% target, {model_name} (last {HEALTH_RECENT_DAYS} trading days vs the "
          f"{HEALTH_REFERENCE_DAYS // 252} years before) ===")
    print(f"Recent window             : {start} -> {end}")
    for label, st in (("Last 12 months", r), ("Previous 10 years", ref)):
        print(f"{label:26s}: 3%+ moves {st['events']}, alerts {st['alerts']}, correct alerts {st['hits']} "
              f"(precision {st['precision']:.0%}, recall {st['recall']:.0%})")
    print(f"MODEL HEALTH: {status} - {reason}")


TASKS = {
    "target_bigmove": dict(
        label=f"|next-day return| >= {THRESHOLD:.0%}",
        positive_meaning="3%+ move", negative_meaning="no 3% move",
        models=("logreg", "rf"),
    ),
    "target_move2": dict(
        label=f"|next-day return| >= {THRESHOLD_2:.0%}",
        positive_meaning="2%+ move", negative_meaning="no 2% move",
        models=("logreg",),  # RF adds little here and doubles the backtest time
    ),
    "target_dir": dict(
        label="next-day return > 0 (up)",
        positive_meaning="up day", negative_meaning="down day",
        models=("logreg", "rf"),
    ),
}


def main():
    print("Downloading ^GSPC data from Yahoo Finance...")
    df = download_data()
    print(f"Downloaded {len(df):,} rows, {df.index.min().date()} -> {df.index.max().date()}")
    vix = download_data(cache_path=VIX_CACHE_PATH, ticker="^VIX")
    print(f"Downloaded {len(vix):,} VIX rows, {vix.index.min().date()} -> {vix.index.max().date()}")

    feat = build_features(df, vix)
    labeled, live_row = split_labeled_and_live(feat)
    print(f"Labeled feature rows (used for training/backtest): {len(labeled):,}")

    for target_col, meta in TASKS.items():
        print(f"\n{'#' * 70}\nTARGET: {meta['label']}\n{'#' * 70}")
        for model_name in meta["models"]:
            results = walk_forward_backtest(labeled, target_col, model_name=model_name)
            if target_col == "target_bigmove" and model_name == "logreg":
                health_results = results
            evaluate(
                results,
                label=f"Walk-forward backtest ({model_name}), predicting {meta['label']}",
                positive_meaning=meta["positive_meaning"],
                negative_meaning=meta["negative_meaning"],
            )
            out_path = f"backtest_results_{target_col}_{model_name}.csv"
            results.to_csv(out_path)
            print(f"Saved detailed predictions to {out_path}")

    print_model_health(health_results, "logreg")

    if live_row is not None:
        as_of = live_row.index[0].date()
        print(f"\n=== Live prediction (as of close on {as_of}) ===")
        for target_col, meta in TASKS.items():
            for model_name in meta["models"]:
                prob, thr = predict_live(labeled, live_row, target_col, model_name=model_name)
                call = meta["positive_meaning"] if prob >= thr else meta["negative_meaning"]
                print(f"[{meta['label']:35s}] {model_name:8s}: P({meta['positive_meaning']}) = {prob:.1%}"
                      f"  (alert threshold {thr:.1%}) -> {call}")
    else:
        print("\nLive prediction skipped: latest row has missing feature values (holiday/data lag).")


if __name__ == "__main__":
    main()
