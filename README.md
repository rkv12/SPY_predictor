# S&P 500 Next-Day Predictor

Predicts, using only information available at today's market close, two things about **tomorrow's** S&P 500 (`^GSPC`) session:

1. **Magnitude** — will the close-to-close move be **≥3% in either direction**?
2. **Direction** — will the close-to-close move be **positive (up)**?

Both are backtested walk-forward over ~40 years of daily data (1985-2026) pulled from Yahoo Finance, with no look-ahead bias.

## Files

| File | Purpose |
|---|---|
| `sp500_1pct_predictor.py` | Main script: downloads data, builds features, backtests both targets, prints today's live prediction |
| `sp500_data_cache.csv` | Cached OHLCV download (auto-refreshed when >4 days stale) so reruns skip the network fetch |
| `backtest_results_target_bigmove_{logreg,rf}.csv` | Per-day out-of-sample predictions for the 3%-move target, one row per trading day 1990-2026 |
| `backtest_results_target_dir_{logreg,rf}.csv` | Same, for the up/down direction target |

## How it works

### Data
- Source: Yahoo Finance via the `yfinance` package, ticker `^GSPC`, `auto_adjust=True`.
- ~40 years of daily OHLCV (1985-07 to present), cached locally to avoid re-downloading on every run.

### Features (known as of day T's close)
`ret_1/2/5/10` (past returns), `vol_5/10/20` (rolling return volatility), `range_pct` (high-low range), `gap_pct` (overnight gap), `dist_sma20/50` (distance from moving averages), `rsi_14`, `vol_chg` (volume change).

### Targets (both describe day T+1, predicted using only day-T information)
- `target_bigmove` = 1 if `|return on T+1| >= 3%` else 0
- `target_dir` = 1 if `return on T+1 > 0` else 0

### Models
Two classifiers trained per target: `LogisticRegression(class_weight='balanced')` and `RandomForestClassifier(n_estimators=300, max_depth=6, class_weight='balanced', n_jobs=-1)`, both on `StandardScaler`-normalized features.

### Backtest methodology
Walk-forward / expanding window: refit every 63 trading days (~1 quarter) using only data available up to that point, predict the next quarter, then roll forward. No shuffling, no future information ever enters a training window. This is the same discipline used in [sp500_1pct_predictor.py](sp500_1pct_predictor.py)'s `walk_forward_backtest()`.

## Backtested results

The previous published table describes the original 1% target and is not valid for this 3% configuration. Rerun `sp500_1pct_predictor.py` to generate fresh walk-forward metrics and detailed CSV files.

### Reading the 3% model honestly

- The magnitude target is now `|next-day return| >= 3%`; the existing 1% performance metrics, baseline rates, and recall figures should not be reused.
- The 3% event is rarer, so overall accuracy may look high simply because the model predicts no 3% move frequently. Compare against the majority-class baseline and inspect precision, recall, F1, and ROC AUC.
- **The direction model has no real skill.** AUC near 0.52 is barely different from 0.50 (pure noise), and accuracy should be compared against always predicting up. **Do not treat the direction output as a trading signal.**
- If you ever see a daily-direction model claiming >80-90% out-of-sample accuracy, treat it as a red flag for data leakage or an evaluation bug, not a discovered edge.

## Running it

```powershell
python sp500_1pct_predictor.py
```

Prints the full walk-forward backtest for both targets/both models, then a **live prediction** section using today's close (all available labeled history, both models, both targets). Detailed per-day predictions are written to the `backtest_results_*.csv` files.

### Requirements
`yfinance`, `pandas`, `numpy`, `scikit-learn` (all standard `pip install`).

### Performance notes
- Random Forest fits use `n_jobs=-1` (all CPU cores) — ~5.5x faster per fit than single-threaded, with **identical predictions** (sklearn derives each tree's random state independently of parallelization).
- The Yahoo Finance download is cached to `sp500_data_cache.csv` and reused if it's less than 4 days old and covers the requested date range, avoiding a network round-trip on every run.

## Automated daily run (cloud routine)

A recurring cloud routine reruns the live-prediction logic every US trading day and posts the result to its own claude.ai page (no local machine required):

- **Routine**: "S&P 500 Daily Prediction" — https://claude.ai/code/routines/trig_01TVdJqsQrSAMi9vyV4H4ZP8
- **Schedule**: fires twice daily in UTC (20:30 and 21:30) to bracket 4:30pm US Eastern under both EDT and EST. A built-in guard checks the actual New York local time first and only produces a report on the firing that's genuinely ~4:30pm ET — so it self-corrects across the DST boundary with no manual cron update needed.
- **Notification**: results appear on the routine's claude.ai page; no push/email/Slack alert is wired up.
- The routine is self-contained (re-implements the same feature/target/model logic above from its prompt) since cloud routines run in an isolated sandbox with no access to this local project folder.

## Known limitations

- Single ticker (`^GSPC`), single data source (Yahoo Finance) - no cross-validation against a second vendor.
- Features are technical/price-based only - no macro, sentiment, or options-market (VIX) inputs.
- Walk-forward refit cadence is quarterly (63 trading days), not daily, as a speed/accuracy tradeoff.
- The direction target is included for completeness and comparison, not because it's a usable trading signal (see above).
