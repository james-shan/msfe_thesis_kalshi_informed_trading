#!/usr/bin/env python3
"""
Build validation-ready VPIN input from raw trade parquet files (Option B: weekly proportional buckets).

Per (contract, week_id):
- V_w = weekly volume; D_w = count of calendar days with ≥1 trade.
- B_w = 50 if D_w >= 5, else max(10, round(50 * D_w / 7)).
- V_bucket,w = V_w / B_w; equal-volume buckets (last bucket may be smaller).
- Imbalance (for VPIN) = |yes_vol - no_vol| / V_bucket,w (target denominator).
- W_w = min(50, max(10, floor(B_w / 3))) with planned B_w; VPIN = rolling mean of imbalance within week only.

week_id uses ISO week (e.g. 2024-W03). Global bucket_id is still monotonic per contract for downstream scripts.

Run from the project root (Thesis/):
    python scripts/vpin_bucket_v2.py --trades-root data/trades/sports
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, *args, **kwargs):
        return iterable


def _iso_week_id(ts: pd.Series) -> pd.Series:
    """ISO week label like 2024-W01 (%G ISO week-year, %V week number)."""
    return ts.dt.strftime("%G-W%V")


def active_trading_days(week_df: pd.DataFrame) -> int:
    """Count distinct calendar days that have at least one trade."""
    return int(week_df["ts"].dt.normalize().nunique())


def planned_bucket_count(D_w: int) -> int:
    """Return the planned number of equal-volume buckets for a week with D_w active trading days."""
    if D_w >= 5:
        return 50
    return max(10, int(round(50 * D_w / 7.0)))


def adaptive_vpin_window_planned(b_w: int) -> int:
    """W_w = min(50, max(10, floor(B_w / 3))) — rolling window size for weekly VPIN."""
    return int(min(50, max(10, b_w // 3)))


def build_equal_volume_buckets_week(
    week_df: pd.DataFrame,
    v_bucket_target: float,
    *,
    bucket_id_start: int,
) -> pd.DataFrame:
    """
    Create equal-volume buckets for one contract-week.

    Splits individual trades across bucket boundaries when needed.
    A final partial bucket is flushed if any volume remains after all trades.
    """
    if week_df.empty or v_bucket_target <= 0:
        return pd.DataFrame()

    d = week_df.sort_values("ts").reset_index(drop=True)
    sizes = d["size"].to_numpy(dtype=float, copy=False)
    sides = d["side"].to_numpy(copy=False)
    times = d["ts"].to_numpy(copy=False)

    out_bucket: List[int] = []
    out_start: List[pd.Timestamp] = []
    out_end: List[pd.Timestamp] = []
    out_yes: List[float] = []
    out_no: List[float] = []
    out_actual_vol: List[float] = []

    bucket_id = bucket_id_start
    cur_yes = 0.0
    cur_no = 0.0
    cur_total = 0.0
    bucket_start_time = None

    def close_bucket(end_ts: pd.Timestamp) -> None:
        nonlocal bucket_id, cur_yes, cur_no, cur_total, bucket_start_time
        bucket_id += 1
        out_bucket.append(bucket_id)
        out_start.append(bucket_start_time)
        out_end.append(end_ts)
        out_yes.append(cur_yes)
        out_no.append(cur_no)
        out_actual_vol.append(cur_yes + cur_no)
        cur_yes = 0.0
        cur_no = 0.0
        cur_total = 0.0
        bucket_start_time = None

    for i in range(len(d)):
        remaining = sizes[i]
        side = sides[i]
        ts = times[i]

        while remaining > 0:
            if bucket_start_time is None:
                bucket_start_time = ts

            space = v_bucket_target - cur_total
            alloc = remaining if remaining <= space else space
            if side == "yes":
                cur_yes += alloc
            else:
                cur_no += alloc
            cur_total += alloc
            remaining -= alloc

            if cur_total >= v_bucket_target or np.isclose(cur_total, v_bucket_target):
                close_bucket(ts)

    # Flush any remaining partial bucket
    if cur_total > 0 and bucket_start_time is not None:
        close_bucket(times[len(times) - 1])

    if not out_bucket:
        return pd.DataFrame()

    out = pd.DataFrame(
        {
            "bucket_id": out_bucket,
            "bucket_start_time": out_start,
            "bucket_end_time": out_end,
            "buy_yes_volume": out_yes,
            "buy_no_volume": out_no,
            "total_volume": out_actual_vol,
            "v_bucket_target": v_bucket_target,
        }
    )
    out["imbalance"] = (out["buy_yes_volume"] - out["buy_no_volume"]).abs() / v_bucket_target
    return out


def compute_contract_vpin_weekly_option_b(
    contract_df: pd.DataFrame,
    *,
    drop_low_reliability_weeks: bool = False,
) -> pd.DataFrame:
    """
    Compute weekly Option-B VPIN for a single contract.

    Iterates over ISO weeks, adaptively sets bucket count based on active trading days,
    builds equal-volume buckets per week, and computes rolling VPIN within each week.
    """
    d = contract_df.sort_values("ts").reset_index(drop=True).copy()
    if d.empty:
        return pd.DataFrame()

    d["week_id"] = _iso_week_id(d["ts"])

    weekly_parts: List[pd.DataFrame] = []
    next_bucket_id = 0

    for week_id, week_df in d.groupby("week_id", sort=True):
        v_w = float(week_df["size"].sum())
        if v_w <= 0:
            continue

        d_w = active_trading_days(week_df)
        b_w = planned_bucket_count(d_w)
        v_bucket = v_w / float(b_w)
        if v_bucket <= 0:
            continue

        b = build_equal_volume_buckets_week(
            week_df,
            v_bucket_target=v_bucket,
            bucket_id_start=next_bucket_id,
        )
        if b.empty:
            continue

        n_actual = len(b)
        week_low_reliability = n_actual < 10
        if drop_low_reliability_weeks and week_low_reliability:
            continue

        next_bucket_id = int(b["bucket_id"].max())
        w_win = adaptive_vpin_window_planned(b_w)
        b["VPIN"] = b["imbalance"].rolling(window=w_win, min_periods=w_win).mean()
        b["bucket_count"] = b_w
        b["active_days"] = d_w
        b["week_id"] = week_id
        b["bucket_index_week"] = np.arange(1, n_actual + 1, dtype=int)
        b["week_low_reliability"] = week_low_reliability
        b["vpin_window"] = w_win
        weekly_parts.append(b)

    if not weekly_parts:
        return pd.DataFrame()

    out = pd.concat(weekly_parts, ignore_index=True).sort_values("bucket_id").reset_index(drop=True)
    out["market_ticker"] = d["market_ticker"].iloc[0]
    out["event_ticker"] = d["event_ticker"].iloc[0] if "event_ticker" in d.columns else np.nan
    out["contract_total_volume"] = float(d["size"].sum())
    out.rename(columns={"imbalance": "imbalance_ratio"}, inplace=True)
    out["bucket_toxicity"] = out["imbalance_ratio"]
    out["bucket_volume"] = out["v_bucket_target"]
    return out


def latest_price_at_or_before(bucket_times: pd.Series, trade_times: pd.Series, yes_prices: pd.Series) -> np.ndarray:
    """Vectorised last-observed-price lookup: for each bucket end time, return the most recent yes_price."""
    t_bucket = pd.to_datetime(bucket_times, errors="coerce", utc=True).astype("int64").to_numpy()
    t_trade = pd.to_datetime(trade_times, errors="coerce", utc=True).astype("int64").to_numpy()
    p = pd.to_numeric(yes_prices, errors="coerce").to_numpy()
    valid = np.isfinite(t_trade) & np.isfinite(p)
    t_trade = t_trade[valid]
    p = p[valid]
    if len(t_trade) == 0:
        return np.full(len(t_bucket), np.nan, dtype=float)

    order = np.argsort(t_trade, kind="mergesort")
    t_trade = t_trade[order]
    p = p[order]
    idx = np.searchsorted(t_trade, t_bucket, side="right") - 1
    out = np.full(len(t_bucket), np.nan, dtype=float)
    ok = idx >= 0
    out[ok] = p[idx[ok]]
    return out


def load_outcomes(markets_metadata_path: Path) -> pd.DataFrame:
    """Load market resolution outcomes from markets_metadata.csv."""
    m = pd.read_csv(markets_metadata_path, usecols=["ticker", "result", "close_time"])
    m = m.rename(columns={"ticker": "market_ticker"})
    m["resolved_outcome"] = (
        m["result"].astype(str).str.lower().str.strip().map({"yes": 1, "no": 0, "1": 1, "0": 0})
    )
    m["close_time"] = pd.to_datetime(m["close_time"], errors="coerce", utc=True)
    return m[["market_ticker", "resolved_outcome", "close_time"]].drop_duplicates("market_ticker")


def prepare_trade_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise and filter a raw trade DataFrame to the columns needed by this script."""
    need = ["market_ticker", "event_ticker", "ts", "side", "size", "yes_price"]
    keep = [c for c in need if c in df.columns]
    d = df[keep].copy()
    d["ts"] = pd.to_datetime(d["ts"], errors="coerce", utc=True)
    d["side"] = d["side"].astype(str).str.lower().str.strip()
    d["size"] = pd.to_numeric(d["size"], errors="coerce")
    d["yes_price"] = pd.to_numeric(d["yes_price"], errors="coerce")
    d = d.dropna(subset=["market_ticker", "ts", "side", "size"])
    d = d[(d["size"] > 0) & (d["side"].isin(["yes", "no"]))]
    return d


def append_csv(df: pd.DataFrame, path: Path, header_written: bool) -> bool:
    """Append df to a CSV file; write header only on the first call."""
    if df.empty:
        return header_written
    df.to_csv(path, mode="a", header=(not header_written), index=False)
    return True


def csv_category_for_file(trades_root: Path, fp: Path) -> str:
    """Infer category name from the first path component under trades_root."""
    rel = fp.relative_to(trades_root)
    if len(rel.parts) > 1:
        return rel.parts[0]
    return trades_root.name


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Weekly VPIN (Option B): proportional bucket counts + adaptive VPIN window within each week."
    )
    p.add_argument("--trades-root", type=str, default="data/trades/sports",
                   help="Root folder of trade parquets (default: data/trades/sports)")
    p.add_argument("--markets-metadata", type=str, default="data/markets_metadata.csv",
                   help="Path to markets_metadata.csv (default: data/markets_metadata.csv)")
    p.add_argument("--output-validation", type=str,
                   default="output/vpin_results/sports/validation_input_weekly_bucket_v2.csv",
                   help="Output path for validation CSV")
    p.add_argument("--output-vpin", type=str,
                   default="output/vpin_results/sports/vpin_all_weekly_bucket_v2.csv",
                   help="Output path for VPIN bucket CSV")
    p.add_argument(
        "--exclude-subdirs", type=str, default="",
        help="Comma-separated subdirectory names under --trades-root to skip.",
    )
    p.add_argument(
        "--drop-low-reliability-weeks", action="store_true",
        help="Skip contract-weeks with fewer than 10 completed buckets.",
    )
    p.add_argument("--min-trades-per-contract", type=int, default=20)
    p.add_argument("--price-col-scale-100", action="store_true",
                   help="Divide yes_price by 100 (if prices are stored in cents).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    trades_root = Path(args.trades_root)
    markets_meta_path = Path(args.markets_metadata)
    out_val = Path(args.output_validation)
    out_vpin = Path(args.output_vpin)
    out_val.parent.mkdir(parents=True, exist_ok=True)
    out_vpin.parent.mkdir(parents=True, exist_ok=True)
    if out_val.exists():
        out_val.unlink()
    if out_vpin.exists():
        out_vpin.unlink()

    outcomes = load_outcomes(markets_meta_path)
    outcome_map = outcomes.set_index("market_ticker")[["resolved_outcome", "close_time"]]

    files = sorted(trades_root.rglob("*.parquet"))
    excl_raw = (args.exclude_subdirs or "").strip()
    if excl_raw:
        excl = {x.strip() for x in excl_raw.split(",") if x.strip()}
        kept: List[Path] = []
        for fp in files:
            rel = fp.relative_to(trades_root)
            top = rel.parts[0] if rel.parts else ""
            if top in excl:
                continue
            kept.append(fp)
        files = kept
    if not files:
        raise FileNotFoundError(f"No parquet files found under {trades_root} (after excludes)")

    vpin_header_written = False
    val_header_written = False
    total_contracts = 0
    kept_contracts = 0
    total_rows_vpin = 0

    pbar = tqdm(files, desc="Processing trade files", unit="file")
    for fp in pbar:
        try:
            raw = pd.read_parquet(fp)
        except Exception:
            continue
        if raw.empty:
            continue
        if not {"market_ticker", "ts", "side", "size"}.issubset(raw.columns):
            continue
        d = prepare_trade_frame(raw)
        if d.empty:
            continue

        file_category = csv_category_for_file(trades_root, fp)
        for market_ticker, g in d.groupby("market_ticker", sort=False):
            total_contracts += 1
            if len(g) < args.min_trades_per_contract:
                continue

            vpin_df = compute_contract_vpin_weekly_option_b(
                g,
                drop_low_reliability_weeks=args.drop_low_reliability_weeks,
            )
            if vpin_df.empty:
                continue

            yes_price = latest_price_at_or_before(vpin_df["bucket_end_time"], g["ts"], g["yes_price"])
            if args.price_col_scale_100:
                yes_price = yes_price / 100.0
            else:
                # Auto-detect cent-scale prices (Kalshi returns 0-100)
                finite = yes_price[np.isfinite(yes_price)]
                if finite.size > 0 and np.nanmax(finite) > 1.0:
                    yes_price = yes_price / 100.0

            resolved = np.nan
            close_time = pd.NaT
            if market_ticker in outcome_map.index:
                resolved = outcome_map.loc[market_ticker, "resolved_outcome"]
                close_time = outcome_map.loc[market_ticker, "close_time"]

            val_df = pd.DataFrame(
                {
                    "contract_id": vpin_df["market_ticker"],
                    "event_ticker": vpin_df["event_ticker"],
                    "week_id": vpin_df["week_id"],
                    "bucket_index": vpin_df["bucket_id"],
                    "bucket_index_week": vpin_df["bucket_index_week"],
                    "vpin": vpin_df["VPIN"],
                    "imbalance_ratio": vpin_df["imbalance_ratio"],
                    "bucket_count": vpin_df["bucket_count"],
                    "active_days": vpin_df["active_days"],
                    "week_low_reliability": vpin_df["week_low_reliability"],
                    "buy_yes_volume": vpin_df["buy_yes_volume"],
                    "buy_no_volume": vpin_df["buy_no_volume"],
                    "total_volume": vpin_df["total_volume"],
                    "yes_price": yes_price,
                    "resolved_outcome": resolved,
                    "time_to_resolution": (
                        pd.to_datetime(close_time, utc=True)
                        - pd.to_datetime(vpin_df["bucket_end_time"], utc=True)
                    ),
                    "timestamp": vpin_df["bucket_end_time"],
                    "category": file_category,
                }
            )

            vpin_header_written = append_csv(vpin_df, out_vpin, vpin_header_written)
            val_header_written = append_csv(val_df, out_val, val_header_written)
            kept_contracts += 1
            total_rows_vpin += len(vpin_df)

        pbar.set_postfix(contracts=total_contracts, kept=kept_contracts, rows=total_rows_vpin)

    print("\nDone.")
    print(f"Contracts seen: {total_contracts:,}")
    print(f"Contracts kept: {kept_contracts:,}")
    print(f"VPIN bucket rows written: {total_rows_vpin:,}")
    print(f"Saved VPIN buckets:     {out_vpin.resolve()}")
    print(f"Saved validation input: {out_val.resolve()}")


if __name__ == "__main__":
    main()
