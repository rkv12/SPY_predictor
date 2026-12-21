# S&P 500 Next-Day Predictor

Predicts, using only information available at today's market close, three things about **tomorrow's** S&P 500 (`^GSPC`) session:

1. **Magnitude** — will the close-to-close move be **≥3% in either direction**? (headline signal)
2. **Smaller magnitude** — will it be **≥2% in either direction**? (secondary signal, Logistic Regression only)
3. **Direction** — will the close-to-close move be **positive (up)**?

All are backtested walk-forward over ~40 years of daily data (1985-2026) pulled from Yahoo Finance, with no look-ahead bias.

## Files

| File | Purpose |
|---|---|
| `sp500_1pct_predictor.py` | Main script: downloads data, builds features, backtests both targets, prints today's live prediction |
| `vix_data_cache.csv` | Same, for `^VIX` |
| `sp500_data_cache.csv` | Cached OHLCV download (auto-refreshed when >4 days stale) so reruns skip the network fetch |
| `backtest_results_target_bigmove_{logreg,rf}.csv` | Per-day out-of-sample predictions for the 3%-move target, one row per trading day 1990-2026 |
| `backtest_results_target_move2_logreg.csv` | Same, for the 2%-move target |
| `backtest_results_target_dir_{logreg,rf}.csv` | Same, for the up/down direction target |
| `model_workflow.html` | Visual diagram of data, features, targets, models, backtesting, and live predictions |

## How it works

### Data
- Source: Yahoo Finance via the `yfinance` package, tickers `^GSPC` and `^VIX`, `auto_adjust=True`.
- VIX history starts in 1990, so training rows start in 1990 and the first backtest prediction is in 1995.
- ~40 years of daily OHLCV (1985-07 to present), cached locally to avoid re-downloading on every run.

### Features (known as of day T's close)
`ret_1/2/5/10` (past returns), `vol_5/10/20` (rolling return volatility), `range_pct` (high-low range), `gap_pct` (overnight gap), `dist_sma20/50` (distance from moving averages), `rsi_14`, `vol_chg` (volume change), and VIX features: `vix`, `vix_chg_1/5`, `vix_vs_sma20`, `vix_minus_rv20` (implied minus realized volatility).

### Targets (all describe day T+1, predicted using only day-T information)
- `target_bigmove` = 1 if `|return on T+1| >= 3%` else 0
- `target_move2` = 1 if `|return on T+1| >= 2%` else 0
- `target_dir` = 1 if `return on T+1 > 0` else 0

### Models
Two classifiers trained per target (the 2% target uses Logistic Regression only): `LogisticRegression(class_weight='balanced')` and `RandomForestClassifier(n_estimators=300, max_depth=6, class_weight='balanced', n_jobs=-1)`, both on `StandardScaler`-normalized features.

**Alert threshold.** For the 3% and 2% targets, Logistic Regression does not use a fixed 0.5 cut-off. `class_weight='balanced'` inflates its probabilities, and at 0.5 it raised about 7x more alerts than there were 3% days. Instead, each training window is split 75/25: the model is fit on the first part and the threshold with the best F1 on the last part is used. Only training data is involved, so there is no look-ahead. Random Forest and the direction target still use 0.5.

### Backtest methodology
Walk-forward / expanding window: refit every 63 trading days (~1 quarter) using only data available up to that point, predict the next quarter, then roll forward. No shuffling, no future information ever enters a training window. This is the same discipline used in [sp500_1pct_predictor.py](sp500_1pct_predictor.py)'s `walk_forward_backtest()`.

## Backtested results

After each run, the script prints fresh walk-forward metrics through the latest cached data and saves predictions to the `backtest_results_*.csv` files. Published metrics should therefore be regenerated rather than copied from an earlier threshold or date range.

Latest full run (predictions 1995-01-23 to 2026-12-17, 8,029 days, 3%+ moves on 2.49% of days):

| 3% target | LogReg | RF |
|---|---:|---:|
| Alerts raised | 436 | 456 |
| Precision | 19.5% | 21.1% |
| Recall | 42.5% | 48.0% |
| F1 | 26.7% | 29.3% |
| ROC AUC | 0.874 | 0.882 |
| Accuracy | 94.2% | 94.2% |
| Naive baseline (always "no 3% move") | 97.5% | 97.5% |

Change from the previous version (no VIX, LogReg at a fixed 0.5), on the same dates:

| LogReg, 3% target | Before | After |
|---|---:|---:|
| 1995-2026 alerts / precision / recall / F1 | 1,534 / 10.2% / 78.5% / 18.1% | 436 / 19.5% / 42.5% / 26.7% |
| 2015-2026 alerts / precision / recall / F1 | 415 / 10.1% / 70.0% / 17.7% | 58 / 43.1% / 41.7% / 42.4% |
| 2015-2026 ROC AUC | 0.871 | 0.892 |
| 1995-2026 ROC AUC | 0.893 | 0.874 (loses 1985-89 training data, including the 1987 crash) |

The trade-off: far fewer false alarms, but about half of 3% days now go unflagged. The extra realized-volatility features, unweighted LogReg, gradient boosting and a threshold-tuned RF were also tested and did not beat this setup consistently across eras.

### 2% target (LogReg)

A 2% move happens on about 7% of days, nearly three times as often as a 3% move, so the live log can confirm or refute it much sooner. Same features, threshold tuning and walk-forward setup as the 3% model (backtest run 2026-12-21):

| LogReg, 2% target | 1995-2026 | 2015-2026 |
|---|---:|---:|
| Days with a 2%+ move | 588 (7.3%) | 176 (5.9%) |
| Alerts raised | 1,093 | 303 |
| Precision | 27.3% | 30.0% |
| Recall | 50.7% | 51.7% |
| F1 | 35.5% | 38.0% |
| ROC AUC | 0.842 | 0.860 |

A 1% target was also tested and not adopted: a 1% move happens on about 25% of days, the model alerted on about 40% of days, and its precision (45%) was only 1.8x the base rate.

### Reading the 3% model honestly

- Moves that come out of a calm, low-VIX market (for example 2026-11-05, -4.4%) are not predictable from these inputs; the model mostly flags turbulent regimes.
- A 3% event is rare. High accuracy mainly reflects correctly predicting that no 3% move occurred.
- Compare precision, recall, F1, and ROC AUC with the naive majority baseline; do not rely on accuracy alone.
- The 3% Logistic Regression AUC of 0.889 is promising in the historical backtest, but should be validated over additional unseen periods before use as a trading signal.
- The direction model has no demonstrated reliable edge. AUC near 0.50 means it is close to guessing.
- A daily-direction claim above 80–90% should be treated as suspicious because it is likely data leakage or an evaluation bug.

## Model health check

After the backtests, the script compares the 3% LogReg model's last 12 months of out-of-sample alerts with the 10 years before, and prints a line starting `MODEL HEALTH:`.

- `CHECK` means alert precision or recall fell below half its 10-year level. It is only judged when the last 12 months had at least 3 alerts or 3 big moves; fewer is too few to judge.
- A `CHECK` is a prompt for a human to look at what changed. The program does not retrain differently or change itself.

### Tested and not adopted: recency-weighted training

Weighting recent years more heavily (exponential decay, half-lives of 3, 5, 10 and 20 years) did not beat equal weights. F1 since 2015 fell from 0.424 (equal) to 0.403 (20 years), 0.400 (10), 0.371 (5) and 0.354 (3). With about 6 big moves a year, a shorter memory discards useful history of crashes and volatile regimes.

## Workflow diagram

Open [`model_workflow.html`](model_workflow.html) to see a visual diagram of the complete prediction process.

## Running it

```powershell
python sp500_1pct_predictor.py
```

Prints the full walk-forward backtest for every target and model, then a **live prediction** section using today's close (all available labeled history). Detailed per-day predictions are written to the `backtest_results_*.csv` files.

### Requirements
Python 3.13 (tested on 3.13.5). Install the pinned packages with:

```
pip install -r requirements.txt
```

On a new machine nothing else is needed: the first run downloads ^GSPC and ^VIX history from Yahoo Finance and rebuilds the caches, models and thresholds.

### Performance notes
- Random Forest fits use `n_jobs=-1` (all CPU cores) — ~5.5x faster per fit than single-threaded, with **identical predictions** (sklearn derives each tree's random state independently of parallelization).
- The Yahoo Finance download is cached to `sp500_data_cache.csv` and reused if it's less than 4 days old and covers the requested date range, avoiding a network round-trip on every run.

## Automated daily run (cloud scheduled task)

A Claude Code cloud scheduled task runs the predictor every US weekday and logs the result in a Claude Doc. No local machine is needed.

- **Task**: "SPY daily prediction (7pm ET weekdays)" — https://claude.ai/code/routines/trig_01WYxEWukhdACiJKPf3QTbtG
- **Schedule**: weekdays at 7:00pm America/New_York (`CRON_TZ=America/New_York 0 19 * * 1-5`), so it stays at 7pm local time across daylight-saving changes.
- **What it does**: clones this public repo, runs `sp500_1pct_predictor.py` (10-20 minutes), then updates the [SPY daily predictions](https://claude.ai/artifact/PMjWnniP7SXtyw1EdVhpLh) doc. It fills in the actual move for earlier rows, adds one row with the 3%, 2% and direction predictions, and refreshes the Model health section. If Yahoo Finance data is unavailable, it logs a "Run failed" row instead of inventing numbers.
- **Repo access**: the task runs `git clone` itself instead of attaching the repo, because GitHub is not connected to the Claude account. This works only while the repo is public.
- **Notification**: none; open the doc after about 7:30pm ET.
- **Keep in sync**: the task's prompt lists the doc's table columns and the live-prediction lines it reads. Update the prompt whenever either changes.

## Known limitations

- Single ticker (`^GSPC`), single data source (Yahoo Finance) - no cross-validation against a second vendor.
- Features are technical/price-based plus VIX - no macro or sentiment inputs.
- Walk-forward refit cadence is quarterly (63 trading days), not daily, as a speed/accuracy tradeoff.
- The direction target is included for completeness and comparison, not because it's a usable trading signal (see above).
