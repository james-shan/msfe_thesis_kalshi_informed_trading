"""
Step 2 of the processing pipeline: aggregate trades into buckets and compute VPIN.

Two bucketing methods are supported:
  - Volume buckets: divide each market's total volume into N equal slices (default 50).
    Bucket 0 contains the earliest trades; bucket N-1 the latest.
  - Time buckets: aggregate trades by calendar-time window (e.g. "1D", "6H").

For each bucket the following signals are computed:
  - buy_volume / sell_volume       — directional order flow (yes/no side)
  - signed_imbalance               — (buy - sell) / total; directional VPIN proxy
  - VPIN                           — |signed_imbalance|; unsigned toxicity measure
  - bucket_vwap_price              — volume-weighted average price

Output parquets land in output/buckets/{volume | time_<freq>}/{category}.parquet.
"""

from __future__ import annotations

import os
import numpy as np
import pandas as pd


REQUIRED_ENRICHED_TRADE_COLS = {
    "trade_id",
    "ts",
    "event_ticker",
    "market_ticker",
    "category",
    "side",
    "size",
    "price",
    "result",
    "open_time",
    "close_time",
    "expiration_time",
}


# =========================
# Helpers
# =========================

def _require_columns(df: pd.DataFrame, required: set[str], name: str) -> None:
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{name} is missing required columns: {sorted(missing)}")


def _prepare_trade_df(df: pd.DataFrame) -> pd.DataFrame:
    _require_columns(df, REQUIRED_ENRICHED_TRADE_COLS, "enriched trade dataframe")

    out = df.copy()
    out["ts"] = pd.to_datetime(out["ts"], utc=True, errors="coerce")
    out["open_time"] = pd.to_datetime(out["open_time"], utc=True, errors="coerce")
    out["close_time"] = pd.to_datetime(out["close_time"], utc=True, errors="coerce")
    out["expiration_time"] = pd.to_datetime(out["expiration_time"], utc=True, errors="coerce")
    out["side"] = out["side"].astype(str).str.lower().str.strip()

    out = out.sort_values(["market_ticker", "ts", "trade_id"], na_position="last").reset_index(drop=True)
    return out


def _finalize_bucket_features(agg: pd.DataFrame, bucket_type: str) -> pd.DataFrame:
    out = agg.copy()

    out["bucket_type"] = bucket_type

    out["signed_imbalance"] = (
        (out["buy_volume"] - out["sell_volume"])
        / out["bucket_volume"].replace(0, np.nan)
    )
    out["VPIN"] = out["signed_imbalance"].abs()

    out["bucket_dominant_side"] = np.where(
        out["buy_volume"] >= out["sell_volume"],
        "yes",
        "no",
    )

    out["time_from_open_sec"] = (out["bucket_end_ts"] - out["open_time"]).dt.total_seconds()
    out["time_to_expiration_sec"] = (out["expiration_time"] - out["bucket_end_ts"]).dt.total_seconds()

    # Keep close_time as auxiliary only
    out["time_to_close_sec"] = (out["close_time"] - out["bucket_end_ts"]).dt.total_seconds()

    # Canonical default event-time anchor = expiration
    out["time_to_event_sec"] = out["time_to_expiration_sec"]

    out["days_from_open"] = out["time_from_open_sec"] / 86400.0
    out["days_to_expiration"] = out["time_to_expiration_sec"] / 86400.0
    out["days_to_close"] = out["time_to_close_sec"] / 86400.0
    out["days_to_event"] = out["time_to_event_sec"] / 86400.0

    ordered_cols = [
        "bucket_type",
        "bucket_id",
        "event_ticker",
        "market_ticker",
        "category",
        "result",
        "bucket_start_ts",
        "bucket_end_ts",
        "n_trades",
        "bucket_volume",
        "buy_volume",
        "sell_volume",
        "signed_imbalance",
        "VPIN",
        "bucket_dominant_side",
        "bucket_open_price",
        "bucket_close_price",
        "bucket_vwap_price",
        "open_time",
        "close_time",
        "expiration_time",
        "time_from_open_sec",
        "time_to_close_sec",
        "time_to_expiration_sec",
        "time_to_event_sec",
        "days_from_open",
        "days_to_close",
        "days_to_expiration",
        "days_to_event",
    ]
    keep_cols = [c for c in ordered_cols if c in out.columns]
    extra_cols = [c for c in out.columns if c not in keep_cols]
    return out[keep_cols + extra_cols]


def _normalize_freq_label(freq: str) -> str:
    """
    Convert pandas freq string to a filesystem-friendly label.
    Examples:
      1D -> time_1d
      6H -> time_6h
      30min -> time_30min
    """
    return f"time_{freq.lower()}"


# =========================
# Loaders
# =========================

def load_enriched_category(path: str) -> pd.DataFrame:
    df = pd.read_parquet(path)
    return _prepare_trade_df(df)


def load_bucketed_category(path: str) -> pd.DataFrame:
    df = pd.read_parquet(path)
    # keep light validation
    if "bucket_end_ts" in df.columns:
        df["bucket_end_ts"] = pd.to_datetime(df["bucket_end_ts"], utc=True, errors="coerce")
    if "bucket_start_ts" in df.columns:
        df["bucket_start_ts"] = pd.to_datetime(df["bucket_start_ts"], utc=True, errors="coerce")
    return df


# =========================
# Core bucket builders
# =========================

def build_volume_buckets(
    df_trades: pd.DataFrame,
    n_buckets: int = 50,
    min_trades_per_market: int = 1,
) -> pd.DataFrame:
    """
    Fast vectorized volume bucketing across the whole dataframe.
    """
    df = _prepare_trade_df(df_trades)

    trade_counts = df.groupby("market_ticker")["trade_id"].transform("count")
    df = df[trade_counts >= min_trades_per_market].copy()
    if df.empty:
        return pd.DataFrame()

    df["buy_size"] = np.where(df["side"] == "yes", df["size"], 0.0)
    df["sell_size"] = np.where(df["side"] == "no", df["size"], 0.0)
    df["px_times_sz"] = df["price"] * df["size"]

    df["cum_volume"] = df.groupby("market_ticker")["size"].cumsum()
    df["total_volume_market"] = df.groupby("market_ticker")["size"].transform("sum")

    df = df[df["total_volume_market"] > 0].copy()
    if df.empty:
        return pd.DataFrame()

    df["vol_frac"] = df["cum_volume"] / df["total_volume_market"]

    bucket_idx = np.floor(df["vol_frac"] * n_buckets).astype(int)
    bucket_idx = bucket_idx.clip(0, n_buckets - 1)
    df["bucket_id"] = bucket_idx

    agg = (
        df.groupby(["market_ticker", "bucket_id"], as_index=False)
        .agg(
            event_ticker=("event_ticker", "first"),
            category=("category", "first"),
            result=("result", "first"),
            open_time=("open_time", "first"),
            close_time=("close_time", "first"),
            expiration_time=("expiration_time", "first"),
            bucket_start_ts=("ts", "min"),
            bucket_end_ts=("ts", "max"),
            n_trades=("trade_id", "count"),
            bucket_volume=("size", "sum"),
            buy_volume=("buy_size", "sum"),
            sell_volume=("sell_size", "sum"),
            bucket_open_price=("price", "first"),
            bucket_close_price=("price", "last"),
            px_times_sz=("px_times_sz", "sum"),
        )
        .sort_values(["market_ticker", "bucket_id"])
        .reset_index(drop=True)
    )

    agg["bucket_vwap_price"] = agg["px_times_sz"] / agg["bucket_volume"].replace(0, np.nan)
    agg = agg.drop(columns=["px_times_sz"])

    return _finalize_bucket_features(agg, bucket_type="volume")


def build_time_buckets(
    df_trades: pd.DataFrame,
    freq: str = "1D",
    min_trades_per_market: int = 1,
) -> pd.DataFrame:
    """
    Fast vectorized calendar-time bucketing across the whole dataframe.
    """
    df = _prepare_trade_df(df_trades)

    trade_counts = df.groupby("market_ticker")["trade_id"].transform("count")
    df = df[trade_counts >= min_trades_per_market].copy()
    if df.empty:
        return pd.DataFrame()

    df["bucket_key"] = df["ts"].dt.floor(freq)
    df["buy_size"] = np.where(df["side"] == "yes", df["size"], 0.0)
    df["sell_size"] = np.where(df["side"] == "no", df["size"], 0.0)
    df["px_times_sz"] = df["price"] * df["size"]

    agg = (
        df.groupby(["market_ticker", "bucket_key"], as_index=False)
        .agg(
            event_ticker=("event_ticker", "first"),
            category=("category", "first"),
            result=("result", "first"),
            open_time=("open_time", "first"),
            close_time=("close_time", "first"),
            expiration_time=("expiration_time", "first"),
            bucket_start_ts=("ts", "min"),
            bucket_end_ts=("ts", "max"),
            n_trades=("trade_id", "count"),
            bucket_volume=("size", "sum"),
            buy_volume=("buy_size", "sum"),
            sell_volume=("sell_size", "sum"),
            bucket_open_price=("price", "first"),
            bucket_close_price=("price", "last"),
            px_times_sz=("px_times_sz", "sum"),
        )
        .sort_values(["market_ticker", "bucket_key"])
        .reset_index(drop=True)
    )

    agg["bucket_id"] = agg.groupby("market_ticker").cumcount()
    agg["bucket_vwap_price"] = agg["px_times_sz"] / agg["bucket_volume"].replace(0, np.nan)
    agg = agg.drop(columns=["px_times_sz", "bucket_key"])

    return _finalize_bucket_features(agg, bucket_type="time")


# =========================
# Saving helpers
# =========================

def save_bucketed_category(
    df_buckets: pd.DataFrame,
    category: str,
    bucket_kind: str,
    output_dir: str = "output/buckets",
) -> str:
    """
    Save one bucketed category parquet.

    Example paths:
      output/buckets/volume/companies.parquet
      output/buckets/time_1d/companies.parquet
    """
    bucket_dir = os.path.join(output_dir, bucket_kind)
    os.makedirs(bucket_dir, exist_ok=True)
    path = os.path.join(bucket_dir, f"{category}.parquet")
    df_buckets.to_parquet(path, index=False)
    return path


def build_and_save_volume_buckets_for_category(
    category: str,
    enriched_input_dir: str = "output/enriched_trades",
    output_dir: str = "output/buckets",
    n_buckets: int = 50,
    min_trades_per_market: int = 1,
) -> tuple[pd.DataFrame, str]:
    input_path = os.path.join(enriched_input_dir, f"{category}.parquet")
    df = load_enriched_category(input_path)

    buckets = build_volume_buckets(
        df_trades=df,
        n_buckets=n_buckets,
        min_trades_per_market=min_trades_per_market,
    )

    path = save_bucketed_category(
        df_buckets=buckets,
        category=category,
        bucket_kind="volume",
        output_dir=output_dir,
    )
    return buckets, path


def build_and_save_time_buckets_for_category(
    category: str,
    freq: str = "1D",
    enriched_input_dir: str = "output/enriched_trades",
    output_dir: str = "output/buckets",
    min_trades_per_market: int = 1,
) -> tuple[pd.DataFrame, str]:
    input_path = os.path.join(enriched_input_dir, f"{category}.parquet")
    df = load_enriched_category(input_path)

    buckets = build_time_buckets(
        df_trades=df,
        freq=freq,
        min_trades_per_market=min_trades_per_market,
    )

    path = save_bucketed_category(
        df_buckets=buckets,
        category=category,
        bucket_kind=_normalize_freq_label(freq),
        output_dir=output_dir,
    )
    return buckets, path


if __name__ == "__main__":
    vol, vol_path = build_and_save_volume_buckets_for_category(
        category="companies",
        n_buckets=50,
        min_trades_per_market=5,
    )
    print("Volume buckets:", vol.shape)
    print("Saved to:", vol_path)

    tb, tb_path = build_and_save_time_buckets_for_category(
        category="companies",
        freq="1D",
        min_trades_per_market=5,
    )
    print("Time buckets:", tb.shape)
    print("Saved to:", tb_path)