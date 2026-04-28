# Kalshi Prediction Market — Informed Trading Thesis

This project tests whether order-flow imbalance signals (signed imbalance, VPIN) predict
forward price movements in Kalshi binary prediction markets, and whether informed-trading
effects concentrate near contract expiration.

---

## Project Structure

```
Thesis/
├── README.md                            ← you are here
├── pyproject.toml                       ← Python environment (managed by uv)
├── uv.lock
│
├── data/                                ← raw API downloads (created by notebook 01)
│   ├── events_metadata.csv              ← event-level metadata
│   ├── markets_metadata.csv             ← market-level metadata
│   └── trades/
│       └── {category}/
│           └── {event_ticker}.parquet   ← per-event trade histories
│
├── src/                                 ← core processing library
│   ├── build_dataset.py                 ← step 1: enrich raw trades with metadata
│   ├── bucketing.py                     ← step 2: aggregate trades into buckets + VPIN
│   ├── features.py                      ← step 3: forward returns, lags, rolling stats
│   ├── data_pipeline.py                 ← orchestrator: load-or-build any layer
│   └── kalshi_data/                     ← Kalshi API client & download pipeline
│       ├── __init__.py
│       ├── auth.py                      ← RSA auth header generation
│       ├── client.py                    ← HTTP client with retry/rate-limit handling
│       └── pipeline.py                  ← event listing, trade download, metadata builders
│
├── notebooks/                           ← Jupyter notebooks, run in order
│   ├── 01_download_data.ipynb           ← fetch raw data from Kalshi API
│   ├── 02_basic_signal_search.ipynb     ← first-pass signal test (imbalance & VPIN)
│   ├── 03_late_window_analysis.ipynb    ← informed trading near expiration
│   ├── 04_regression_inference.ipynb    ← clustered OLS inference (interactive)
│   ├── 05_vpin_regression_inference.ipynb
│   └── 06_vpin_weekly_other_vw_regression.ipynb
│
├── scripts/                             ← CLI batch scripts
│   ├── run_regression_inference_by_category.py  ← batch OLS (all categories)
│   ├── run_all_trade_categories.py      ← Method A VPIN + forward-bucket returns
│   ├── fwd_return_backtest.py           ← next-bucket entry returns (no TC)
│   ├── fwd_return_tc_backtest.py        ← next-bucket entry returns (with TC)
│   ├── analyze_sports_bucket_windows.py ← first-45 vs last-5 bucket analysis
│   ├── volume_vpin_analysis.py          ← cross-category VPIN vs volume bucket plots
│   └── vpin_bucket_v2.py               ← Method B weekly proportional VPIN
│
└── output/                              ← generated files (not committed)
    ├── enriched_trades/                 ← trade parquets joined with metadata
    ├── buckets/
    │   ├── volume/                      ← volume-bucketed parquets
    │   └── time_1d/                     ← time-bucketed parquets (one dir per freq)
    ├── features/
    │   ├── volume/                      ← feature tables for volume buckets
    │   └── time_1d/
    ├── analysis/                        ← regression CSVs and coefficient plots
    └── vpin_by_category/                ← per-category VPIN CSVs and plots
        └── {category}/
            ├── vpin_df.csv
            ├── vw_fwd_table.csv
            └── *.png
```

---

## Quick Start

### 0. Install dependencies

```bash
cd Thesis
uv sync          # or: pip install -e ".[jupyter]"
```

Requires Python 3.11+. All packages are listed in `pyproject.toml`.

### 1. Download raw data

Open and run **`notebooks/01_download_data.ipynb`**.

- Paste your Kalshi API key and RSA private key into the credentials cell.
- The notebook fetches all settled events, saves `data/events_metadata.csv` and
  `data/markets_metadata.csv`, then downloads per-event trade files into
  `data/trades/{category}/`.
- Re-running is safe — existing files are skipped automatically.

### 2. Explore signals interactively

Open **`notebooks/02_basic_signal_search.ipynb`**.

Set `CATEGORY` and `BUCKET_KIND` at the top:

```python
CATEGORY    = "economics"   # any subfolder name under data/trades/
BUCKET_KIND = "volume"      # "volume"  or  "time_1d", "time_6h", etc.
```

The pipeline builds missing layers automatically (enriched trades → buckets → features)
and caches them under `output/` so subsequent runs are instant.

Signal tests:
- `signed_imbalance → ret_fwd_1 / ret_fwd_3` (directional predictability)
- `VPIN → abs_ret_fwd_1 / abs_ret_fwd_3` (magnitude predictability)

### 3. Test the late-window / informed-trading hypothesis

Open **`notebooks/03_late_window_analysis.ipynb`**.

Same `CATEGORY` / `BUCKET_KIND` controls. Adds:
- Time-windowed subsamples (≤ 30 d, ≤ 7 d, ≤ 3 d, ≤ 1 d to expiration)
- Late volume-bucket subsamples (≥ 80 %, ≥ 90 % of total volume elapsed)
- Combined "late time + late volume" intersection

### 4. Run formal statistical inference

Open **`notebooks/04_regression_inference.ipynb`** for an interactive version,
or run the batch script for all categories at once:

```bash
# From the Thesis/ root
python scripts/run_regression_inference_by_category.py

# Options
python scripts/run_regression_inference_by_category.py \
    --categories financials economics \
    --bucket-kind volume \
    --plots            # also save coefficient PNG plots
```

Results land in `output/analysis/` as CSV files:

| File | Contents |
| :--- | :--- |
| `{cat}_{kind}_reg_baseline.csv` | Baseline OLS: imbalance / VPIN → returns |
| `{cat}_{kind}_reg_controlled.csv` | Controlled OLS: + lags, price, days-to-event |
| `{cat}_{kind}_reg_event_cluster.csv` | Baseline re-run, clustered by event |
| `{cat}_{kind}_reg_late_time.csv` | Windowed subsamples (by days to expiry) |
| `{cat}_{kind}_reg_late_volume.csv` | Late volume-bucket subsamples |
| `{cat}_{kind}_reg_combo_late_vol_event.csv` | ≤ 7 d AND ≥ 90 % volume elapsed |

---

## VPIN Computation — Two Methods

The project implements two distinct approaches to computing VPIN (Volume-Synchronized
Probability of Informed Trading). Both operate on the same raw trade data but differ
in how they define bucket boundaries.

### Method A — Global equal-volume buckets (`run_all_trade_categories.py`)

For each market, the entire trade history is divided into `N = 50` equal-volume buckets
by splitting trades across bucket boundaries when necessary. This matches the original
VPIN methodology.

```
VPIN = |buy_volume - sell_volume| / bucket_volume
signed_imbalance = (buy_volume - sell_volume) / bucket_volume  [directional variant]
```

**Run:**
```bash
python scripts/run_all_trade_categories.py

# Options
python scripts/run_all_trade_categories.py \
    --trades-root data/trades \
    --output-dir  output/vpin_by_category \
    --categories  sports economics
```

Output (per category under `output/vpin_by_category/{category}/`):
- `vpin_df.csv` — bucket-level VPIN table
- `vw_fwd_table.csv` — event-level volume-weighted forward returns
- `category_forward_returns.png` — pooled forward return chart
- `category_forward_returns_errorbar.png` — event-level mean ± SE
- `category_forward_returns_violin.png` — distribution of event-level returns

### Method B — Weekly proportional buckets (`vpin_bucket_v2.py`)

For each (contract, ISO week), the bucket count adapts to the number of active
trading days that week. On days with sparse trading fewer buckets are used, keeping
each bucket representative. VPIN is then a rolling mean of per-bucket imbalance
within the week.

```
D_w = active trading days in week
B_w = 50 if D_w >= 5, else max(10, round(50 * D_w / 7))
V_bucket = weekly_volume / B_w
VPIN     = rolling mean of |yes_vol - no_vol| / V_bucket  (window W_w)
```

**Run:**
```bash
python scripts/vpin_bucket_v2.py \
    --trades-root data/trades/sports \
    --markets-metadata data/markets_metadata.csv
```

Output (under `output/vpin_results/sports/`):
- `vpin_all_weekly_bucket_v2.csv` — full bucket-level VPIN table
- `validation_input_weekly_bucket_v2.csv` — enriched table with prices and outcomes

---

## Forward-Return Backtests

These scripts compute forward returns for positions entered in the direction of
each bucket's signed imbalance (long YES if imbalance > 0; long NO if imbalance < 0).

### Without transaction cost (`fwd_return_backtest.py`)

Entry price is the **next** bucket's VWAP. Exit for horizon `h` is bucket `b+1+h`.
Horizons are 0 – 9 (h = 0 means enter and exit the same bucket; always 0 return).

```bash
# Single file
python scripts/fwd_return_backtest.py \
    --vpin-csv output/vpin_by_category/sports/vpin_df.csv

# All categories under a base directory
python scripts/fwd_return_backtest.py \
    --base-dir output/vpin_by_category
```

Optional flags: `--write-bucket-csv`, `--write-vw-csv`, `--no-plots`, `--no-progress`.

### With transaction cost (`fwd_return_tc_backtest.py`)

Same logic, but each position is charged a dynamic bid–ask spread:

```
cost(P) = 0.0175 × P × (1 − P)   [calibrated to Kalshi's fee structure]
net_ret = (exit_price − entry_price − cost) / entry_price
```

```bash
python scripts/fwd_return_tc_backtest.py \
    --base-dir output/vpin_by_category
```

Both scripts produce error-bar and violin plots per category:
- `next_bucket_fwd_errorbar.png` — event-level VW mean ± 1 SE
- `next_bucket_fwd_violin.png`   — distribution of per-event VW returns

---

## Sports Bucket Window Analysis (`analyze_sports_bucket_windows.py`)

Tests whether forward returns differ between early (first 45) and late (last 5)
volume buckets within each sports market.

```bash
python scripts/analyze_sports_bucket_windows.py \
    --vpin-csv output/vpin_by_category/sports/vpin_df.csv \
    --vw-csv   output/vpin_by_category/sports/vw_fwd_table.csv
```

Outputs (in `--out-dir`, default `output/vpin_by_category/sports/`):
- `sports_window_forward_summary.csv` — mean, std, SE, 95 % CI per window × horizon
- `sports_window_forward_violin.png`  — side-by-side violin distributions
- `sports_window_forward_errorbar.png`— mean ± 95 % CI bars

---

## Cross-Category VPIN Plot (`volume_vpin_analysis.py`)

Computes mean VPIN at each volume bucket position across all contracts in every
category, and plots both equal-weighted and volume-weighted averages.

```bash
python scripts/volume_vpin_analysis.py
```

Reads from `data/trades/{category}/` (all categories by default).  
Outputs to `output/`:
- `volume_vpin_buckets_raw.csv`   — bucket-level data for every contract
- `volume_vpin_by_category.csv`   — aggregated VPIN by category × bucket
- `volume_vpin_by_category.png`   — chart

---

## Processing Pipeline (src/)

```
Raw trades (data/trades/{category}/*.parquet)
        │
        ▼  build_dataset.py
Enriched trades (output/enriched_trades/{category}.parquet)
        │  — joined with event + market metadata
        │  — time features: time_to_expiration_sec, days_to_event, …
        │
        ▼  bucketing.py
Volume or Time buckets (output/buckets/{kind}/{category}.parquet)
        │  — VPIN, signed_imbalance, OHLC, VWAP per bucket
        │
        ▼  features.py
Feature table (output/features/{kind}/{category}.parquet)
        │  — forward returns (ret_fwd_1, ret_fwd_3, …)
        │  — lagged signals (VPIN_lag1, signed_imbalance_lag1, …)
        │  — rolling stats (VPIN_rollmean_3, …)
        │  — time-to-event bins
        │
        ▼  notebooks / scripts
Regression results (output/analysis/)
```

`src/data_pipeline.py` wires these steps together with caching.
Calling `get_feature_table(category, bucket_kind)` triggers the full chain for
any missing intermediate, or loads from disk if everything is already built.

### Key API

```python
from src.data_pipeline import get_feature_table

df = get_feature_table(
    category="sports",
    bucket_kind="volume",   # or "time_1d", "time_6h", etc.
    rebuild=False,          # set True to force a full rebuild
)
```

---

## Key Concepts

| Term | Definition |
| :--- | :--- |
| **Volume bucket** | A fixed share of a market's total traded volume (e.g. 1/50). Bucket 0 = earliest trades; 49 = latest. Trades are split across boundaries so every bucket holds exactly the same volume. |
| **Time bucket** | Trades aggregated over a calendar-time window (e.g. one day). |
| **VPIN** | Volume-Synchronized Probability of Informed Trading. `= |buy_vol - sell_vol| / bucket_vol`. Measures order-flow toxicity. |
| **Signed imbalance** | `(buy_vol - sell_vol) / bucket_vol`. Directional version of VPIN: positive → net buying pressure. |
| **Forward return** | `price_{t+h} / price_t − 1` over `h` buckets ahead, within the same market. |
| **yes side** | A trade on the YES outcome (buy YES contract). Counted as buy volume. |
| **no side** | A trade on the NO outcome (buy NO contract). Counted as sell volume. |

---

## Notes

- All notebooks call `os.chdir(ROOT)` at startup so relative paths (`data/`, `output/`)
  resolve correctly regardless of how Jupyter was launched.
- All CLI scripts in `scripts/` should be run from the **project root** (`Thesis/`), not
  from inside `scripts/`.  Default paths assume the working directory is the project root.
- The `output/` directory is not committed to git — regenerate by re-running the pipeline.
- The `data/` directory contains raw API data; back it up separately or re-download via notebook 01.
