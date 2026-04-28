"""
Step 1 of the processing pipeline: build enriched trade tables.

Reads raw per-event trade parquets from data/trades/{category}/ and joins
them with events_metadata.csv and markets_metadata.csv to produce a single
enriched parquet per category under output/enriched_trades/.

Added columns include market/event metadata, time features
(time_to_expiration_sec, days_to_event, …), and normalised side/result values.
"""

from __future__ import annotations

import os
from typing import Iterable, Optional

import pandas as pd
from tqdm.auto import tqdm


# =========================
# Config / required columns
# =========================

EVENTS_METADATA_FILE = "events_metadata.csv"
MARKETS_METADATA_FILE = "markets_metadata.csv"
TRADES_SUBDIR = "trades"

REQUIRED_EVENT_COLS = {
    "event_ticker",
    "series_ticker",
    "category",
    "title",
    "sub_title",
    "mutually_exclusive",
    "num_markets",
    "num_resolved_yes",
    "num_resolved_no",
    "earliest_open_time",
    "latest_close_time",
    "latest_expiration_time",
}

REQUIRED_MARKET_COLS = {
    "ticker",
    "event_ticker",
    "result",
    "status",
    "market_type",
    "open_time",
    "close_time",
    "expiration_time",
    "expected_expiration_time",
    "open_interest_fp",
    "volume_fp",
    "volume_24h_fp",
}

REQUIRED_TRADE_COLS = {
    "ts",
    "event_ticker",
    "market_ticker",
    "yes_price",
    "no_price",
    "price",
    "size",
    "side",
    "trade_id",
}


# =========================
# Helpers
# =========================

def _parse_datetime_columns(df: pd.DataFrame, cols: Iterable[str]) -> pd.DataFrame:
    """Parse named columns to UTC-aware datetime, coercing unparseable values to NaT."""
    df = df.copy()
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], utc=True, errors="coerce")
    return df


def _require_columns(df: pd.DataFrame, required: set[str], name: str) -> None:
    """Raise ValueError if any required column is absent from df."""
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{name} is missing required columns: {sorted(missing)}")


def _get_available_categories(base_path: str, trades_subdir: str = TRADES_SUBDIR) -> list[str]:
    trades_base = os.path.join(base_path, trades_subdir)
    if not os.path.exists(trades_base):
        raise FileNotFoundError(f"Trades directory not found: {trades_base}")

    return sorted(
        d for d in os.listdir(trades_base)
        if os.path.isdir(os.path.join(trades_base, d)) and not d.startswith(".")
    )


def _get_trade_files_for_category(
    base_path: str,
    category: str,
    trades_subdir: str = TRADES_SUBDIR,
) -> list[tuple[str, str]]:
    """
    Returns list of (event_ticker, parquet_path) for one category.
    """
    cat_dir = os.path.join(base_path, trades_subdir, category)
    if not os.path.exists(cat_dir):
        raise FileNotFoundError(f"Category folder not found: {cat_dir}")

    files = []
    for fname in sorted(os.listdir(cat_dir)):
        if fname.endswith(".parquet"):
            event_ticker = fname.replace(".parquet", "")
            files.append((event_ticker, os.path.join(cat_dir, fname)))
    return files


# =========================
# Metadata loaders
# =========================

def load_events_metadata(base_path: str) -> pd.DataFrame:
    path = os.path.join(base_path, EVENTS_METADATA_FILE)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Could not find {path}")

    df = pd.read_csv(path)
    _require_columns(df, REQUIRED_EVENT_COLS, EVENTS_METADATA_FILE)

    dt_cols = [
        "last_updated_ts",
        "earliest_open_time",
        "latest_close_time",
        "latest_expiration_time",
    ]
    df = _parse_datetime_columns(df, dt_cols)
    return df


def load_markets_metadata(base_path: str) -> pd.DataFrame:
    path = os.path.join(base_path, MARKETS_METADATA_FILE)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Could not find {path}")

    df = pd.read_csv(path)
    _require_columns(df, REQUIRED_MARKET_COLS, MARKETS_METADATA_FILE)

    dt_cols = [
        "open_time",
        "close_time",
        "expiration_time",
        "expected_expiration_time",
    ]
    df = _parse_datetime_columns(df, dt_cols)

    if "result" in df.columns:
        df["result"] = df["result"].astype(str).str.lower().str.strip()
    if "status" in df.columns:
        df["status"] = df["status"].astype(str).str.lower().str.strip()
    if "market_type" in df.columns:
        df["market_type"] = df["market_type"].astype(str).str.lower().str.strip()

    return df


# =========================
# Trade loader
# =========================

def load_event_trades(parquet_path: str) -> pd.DataFrame:
    if not os.path.exists(parquet_path):
        raise FileNotFoundError(f"Could not find {parquet_path}")

    cols = [
        "ts",
        "event_ticker",
        "market_ticker",
        "yes_price",
        "no_price",
        "price",
        "size",
        "side",
        "trade_id",
    ]

    df = pd.read_parquet(parquet_path, columns=cols)
    _require_columns(df, REQUIRED_TRADE_COLS, f"trade parquet: {parquet_path}")

    df = _parse_datetime_columns(df, ["ts"])
    df["side"] = df["side"].astype(str).str.lower().str.strip()
    df["event_ticker"] = df["event_ticker"].astype(str)
    df["market_ticker"] = df["market_ticker"].astype(str)
    df["trade_id"] = df["trade_id"].astype(str)

    return df


# =========================
# Core builder
# =========================

def build_enriched_trades_for_category(
    base_path: str,
    category: str,
    resolved_only: bool = True,
    mutually_exclusive_only: bool = False,
    trades_subdir: str = TRADES_SUBDIR,
    max_files: Optional[int] = None,
) -> pd.DataFrame:
    """
    Build canonical enriched trade-level data for ONE category.
    """
    df_events = load_events_metadata(base_path)
    df_markets = load_markets_metadata(base_path)

    # Optional filtering at metadata level
    if resolved_only:
        df_markets = df_markets[df_markets["result"].isin(["yes", "no"])].copy()

    if mutually_exclusive_only:
        keep_events = df_events.loc[df_events["mutually_exclusive"] == True, "event_ticker"]
        df_events = df_events[df_events["event_ticker"].isin(keep_events)].copy()
        df_markets = df_markets[df_markets["event_ticker"].isin(keep_events)].copy()

    # Prebuild lookup maps (faster than repeated merges)
    market_cols = [
        "result",
        "status",
        "market_type",
        "open_time",
        "close_time",
        "expiration_time",
        "expected_expiration_time",
        "open_interest_fp",
        "volume_fp",
        "volume_24h_fp",
    ]
    event_cols = [
        "series_ticker",
        "category",
        "title",
        "sub_title",
        "mutually_exclusive",
        "num_markets",
        "num_resolved_yes",
        "num_resolved_no",
        "earliest_open_time",
        "latest_close_time",
        "latest_expiration_time",
    ]

    market_idx = df_markets.set_index("ticker")
    event_idx = df_events.set_index("event_ticker")

    market_maps = {col: market_idx[col] for col in market_cols}
    event_maps = {col: event_idx[col] for col in event_cols}

    files = _get_trade_files_for_category(
        base_path=base_path,
        category=category,
        trades_subdir=trades_subdir,
    )
    if max_files is not None:
        files = files[:max_files]

    pieces = []

    for event_ticker_from_path, path in tqdm(files, desc=f"Building {category}", unit="file"):
        df = load_event_trades(path)

        # Attach market metadata
        for col, mapper in market_maps.items():
            df[col] = df["market_ticker"].map(mapper)

        # Attach event metadata
        for col, mapper in event_maps.items():
            df[col] = df["event_ticker"].map(mapper)

        # Fallback category from folder
        df["category_from_path"] = category
        df["category"] = df["category"].fillna(category)

        # Optional row-level filtering after maps
        if resolved_only:
            df = df[df["result"].isin(["yes", "no"])].copy()

        if mutually_exclusive_only:
            df = df[df["mutually_exclusive"] == True].copy()

        if df.empty:
            continue

        # Time features
        df["time_from_open_sec"] = (df["ts"] - df["open_time"]).dt.total_seconds()
        df["time_to_expiration_sec"] = (df["expiration_time"] - df["ts"]).dt.total_seconds()

        # Keep close_time as auxiliary only if you still want it
        df["time_to_close_sec"] = (df["close_time"] - df["ts"]).dt.total_seconds()

        # Canonical default event-time anchor = expiration
        df["time_to_event_sec"] = df["time_to_expiration_sec"]

        df["trade_date"] = df["ts"].dt.date
        df["days_from_open"] = df["time_from_open_sec"] / 86400.0
        df["days_to_expiration"] = df["time_to_expiration_sec"] / 86400.0
        df["days_to_close"] = df["time_to_close_sec"] / 86400.0
        df["days_to_event"] = df["time_to_event_sec"] / 86400.0

        pieces.append(df)

    if not pieces:
        raise ValueError(f"No trade data found after filtering for category={category}")

    out = pd.concat(pieces, ignore_index=True)
    out = out.sort_values(["market_ticker", "ts", "trade_id"]).reset_index(drop=True)

    ordered_cols = [
        "trade_id",
        "ts",
        "trade_date",
        "event_ticker",
        "market_ticker",
        "category",
        "category_from_path",
        "series_ticker",
        "side",
        "size",
        "price",
        "yes_price",
        "no_price",
        "result",
        "status",
        "market_type",
        "mutually_exclusive",
        "num_markets",
        "num_resolved_yes",
        "num_resolved_no",
        "open_time",
        "close_time",
        "expiration_time",
        "expected_expiration_time",
        "earliest_open_time",
        "latest_close_time",
        "latest_expiration_time",
        "open_interest_fp",
        "volume_fp",
        "volume_24h_fp",
        "time_from_open_sec",
        "time_to_close_sec",
        "time_to_expiration_sec",
        "time_to_event_sec",
        "days_from_open",
        "days_to_close",
        "days_to_expiration",
        "days_to_event",
        "title",
        "sub_title",
    ]
    keep_cols = [c for c in ordered_cols if c in out.columns]
    extra_cols = [c for c in out.columns if c not in keep_cols]
    out = out[keep_cols + extra_cols]

    return out


def save_enriched_category(
    df: pd.DataFrame,
    category: str,
    output_dir: str = "output/enriched_trades",
) -> str:
    """Persist an enriched trade DataFrame to parquet and return the file path."""
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f"{category}.parquet")
    df.to_parquet(path, index=False)
    return path


def build_and_save_category(
    base_path: str,
    category: str,
    resolved_only: bool = True,
    mutually_exclusive_only: bool = False,
    trades_subdir: str = TRADES_SUBDIR,
    output_dir: str = "output/enriched_trades",
    max_files: Optional[int] = None,
) -> tuple[pd.DataFrame, str]:
    """Build enriched trades for one category and save to parquet. Returns (df, path)."""
    df = build_enriched_trades_for_category(
        base_path=base_path,
        category=category,
        resolved_only=resolved_only,
        mutually_exclusive_only=mutually_exclusive_only,
        trades_subdir=trades_subdir,
        max_files=max_files,
    )
    path = save_enriched_category(df, category=category, output_dir=output_dir)
    return df, path


def build_and_save_all_categories(
    base_path: str,
    categories: Optional[list[str]] = None,
    resolved_only: bool = True,
    mutually_exclusive_only: bool = False,
    trades_subdir: str = TRADES_SUBDIR,
    output_dir: str = "output/enriched_trades",
    max_files_per_category: Optional[int] = None,
) -> dict[str, str]:
    """Build and save enriched trades for all (or selected) categories. Returns {category: path}."""
    available_categories = _get_available_categories(base_path, trades_subdir=trades_subdir)
    cats = categories if categories is not None else available_categories
    cats = [c for c in cats if c in available_categories]

    saved_paths = {}

    for cat in cats:
        df, path = build_and_save_category(
            base_path=base_path,
            category=cat,
            resolved_only=resolved_only,
            mutually_exclusive_only=mutually_exclusive_only,
            trades_subdir=trades_subdir,
            output_dir=output_dir,
            max_files=max_files_per_category,
        )
        print(f"Saved {cat}: {path} | shape={df.shape}")
        saved_paths[cat] = path

    return saved_paths


if __name__ == "__main__":
    BASE_PATH = "data"

    # Example 1: build one category
    df_companies, saved_path = build_and_save_category(
        base_path=BASE_PATH,
        category="companies",
        resolved_only=True,
        mutually_exclusive_only=False,
        max_files=None,  # set e.g. 10 for quick dev
    )
    print(df_companies.head())
    print(df_companies.shape)
    print("Saved to:", saved_path)

    # Example 2: build all selected categories
    # saved = build_and_save_all_categories(
    #     base_path=BASE_PATH,
    #     categories=["companies", "economics", "financials"],
    #     resolved_only=True,
    #     mutually_exclusive_only=False,
    # )
    # print(saved)