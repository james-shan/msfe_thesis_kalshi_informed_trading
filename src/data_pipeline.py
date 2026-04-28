from __future__ import annotations

import os
from typing import Optional

import pandas as pd

from src.build_dataset import (
    build_and_save_category,
)
from src.bucketing import (
    build_and_save_time_buckets_for_category,
    build_and_save_volume_buckets_for_category,
    load_bucketed_category,
    load_enriched_category,
)
from src.features import (
    build_and_save_basic_features_for_category,
    load_bucket_features_input,
)


# =========================
# Default paths
# =========================

ENRICHED_DIR = "output/enriched_trades"
BUCKETS_DIR = "output/buckets"
FEATURES_DIR = "output/features"


# =========================
# Path helpers
# =========================

def _normalize_bucket_kind(bucket_kind: str) -> str:
    return bucket_kind.lower().strip()


def _bucket_kind_from_freq(freq: str) -> str:
    return f"time_{freq.lower()}"


def get_enriched_path(category: str, enriched_dir: str = ENRICHED_DIR) -> str:
    return os.path.join(enriched_dir, f"{category}.parquet")


def get_bucket_path(
    category: str,
    bucket_kind: str,
    buckets_dir: str = BUCKETS_DIR,
) -> str:
    return os.path.join(buckets_dir, bucket_kind, f"{category}.parquet")


def get_feature_path(
    category: str,
    bucket_kind: str,
    features_dir: str = FEATURES_DIR,
) -> str:
    return os.path.join(features_dir, bucket_kind, f"{category}.parquet")


# =========================
# Exists checks
# =========================

def enriched_exists(category: str, enriched_dir: str = ENRICHED_DIR) -> bool:
    return os.path.exists(get_enriched_path(category, enriched_dir=enriched_dir))


def buckets_exist(
    category: str,
    bucket_kind: str,
    buckets_dir: str = BUCKETS_DIR,
) -> bool:
    return os.path.exists(get_bucket_path(category, bucket_kind, buckets_dir=buckets_dir))


def features_exist(
    category: str,
    bucket_kind: str,
    features_dir: str = FEATURES_DIR,
) -> bool:
    return os.path.exists(get_feature_path(category, bucket_kind, features_dir=features_dir))


# =========================
# Build / ensure layer
# =========================

def ensure_enriched_trades(
    category: str,
    base_path: str = "data",
    enriched_dir: str = ENRICHED_DIR,
    resolved_only: bool = True,
    mutually_exclusive_only: bool = False,
    rebuild: bool = False,
    max_files: Optional[int] = None,
    verbose: bool = True,
) -> str:
    """
    Ensure enriched trade parquet exists for one category.
    Returns the parquet path.
    """
    out_path = get_enriched_path(category, enriched_dir=enriched_dir)

    if (not rebuild) and os.path.exists(out_path):
        if verbose:
            print(f"Using existing enriched trades: {out_path}")
        return out_path

    if verbose:
        print(f"Building enriched trades for {category}...")

    _, saved_path = build_and_save_category(
        base_path=base_path,
        category=category,
        resolved_only=resolved_only,
        mutually_exclusive_only=mutually_exclusive_only,
        output_dir=enriched_dir,
        max_files=max_files,
    )
    return saved_path


def ensure_bucket_table(
    category: str,
    bucket_kind: str,
    base_path: str = "data",
    enriched_dir: str = ENRICHED_DIR,
    buckets_dir: str = BUCKETS_DIR,
    resolved_only: bool = True,
    mutually_exclusive_only: bool = False,
    rebuild: bool = False,
    max_files: Optional[int] = None,
    n_buckets: int = 50,
    time_freq: str = "1D",
    min_trades_per_market: int = 1,
    verbose: bool = True,
) -> str:
    """
    Ensure bucket parquet exists for one category and bucket kind.
    bucket_kind can be:
      - "volume"
      - "time_1d", "time_6h", etc.
    Returns the parquet path.
    """
    bucket_kind = _normalize_bucket_kind(bucket_kind)
    out_path = get_bucket_path(category, bucket_kind, buckets_dir=buckets_dir)

    if (not rebuild) and os.path.exists(out_path):
        if verbose:
            print(f"Using existing bucket table: {out_path}")
        return out_path

    # Ensure enriched trades first
    ensure_enriched_trades(
        category=category,
        base_path=base_path,
        enriched_dir=enriched_dir,
        resolved_only=resolved_only,
        mutually_exclusive_only=mutually_exclusive_only,
        rebuild=False,
        max_files=max_files,
        verbose=verbose,
    )

    if bucket_kind == "volume":
        if verbose:
            print(f"Building volume buckets for {category}...")
        _, saved_path = build_and_save_volume_buckets_for_category(
            category=category,
            enriched_input_dir=enriched_dir,
            output_dir=buckets_dir,
            n_buckets=n_buckets,
            min_trades_per_market=min_trades_per_market,
        )
        return saved_path

    if bucket_kind.startswith("time_"):
        # allow bucket_kind to override time_freq
        freq = bucket_kind.replace("time_", "").upper()
        if verbose:
            print(f"Building time buckets for {category} with freq={freq}...")
        _, saved_path = build_and_save_time_buckets_for_category(
            category=category,
            freq=freq,
            enriched_input_dir=enriched_dir,
            output_dir=buckets_dir,
            min_trades_per_market=min_trades_per_market,
        )
        return saved_path

    raise ValueError(
        f"Unsupported bucket_kind={bucket_kind}. Use 'volume' or e.g. 'time_1d', 'time_6h'."
    )


def ensure_feature_table(
    category: str,
    bucket_kind: str,
    base_path: str = "data",
    enriched_dir: str = ENRICHED_DIR,
    buckets_dir: str = BUCKETS_DIR,
    features_dir: str = FEATURES_DIR,
    resolved_only: bool = True,
    mutually_exclusive_only: bool = False,
    rebuild: bool = False,
    max_files: Optional[int] = None,
    n_buckets: int = 50,
    time_freq: str = "1D",
    min_trades_per_market: int = 1,
    fwd_horizons: tuple[int, ...] = (1, 3, 5),
    lags: tuple[int, ...] = (1,),
    rolling_windows: tuple[int, ...] = (3, 5),
    verbose: bool = True,
) -> str:
    """
    Ensure feature parquet exists for one category and bucket kind.
    Returns the parquet path.
    """
    bucket_kind = _normalize_bucket_kind(bucket_kind)
    out_path = get_feature_path(category, bucket_kind, features_dir=features_dir)

    if (not rebuild) and os.path.exists(out_path):
        if verbose:
            print(f"Using existing feature table: {out_path}")
        return out_path

    # Ensure bucket table first
    ensure_bucket_table(
        category=category,
        bucket_kind=bucket_kind,
        base_path=base_path,
        enriched_dir=enriched_dir,
        buckets_dir=buckets_dir,
        resolved_only=resolved_only,
        mutually_exclusive_only=mutually_exclusive_only,
        rebuild=False,
        max_files=max_files,
        n_buckets=n_buckets,
        time_freq=time_freq,
        min_trades_per_market=min_trades_per_market,
        verbose=verbose,
    )

    if verbose:
        print(f"Building feature table for {category} / {bucket_kind}...")

    _, saved_path = build_and_save_basic_features_for_category(
        category=category,
        bucket_kind=bucket_kind,
        buckets_input_dir=buckets_dir,
        output_dir=features_dir,
        fwd_horizons=fwd_horizons,
        lags=lags,
        rolling_windows=rolling_windows,
    )
    return saved_path


# =========================
# Load-or-build public API
# =========================

def get_enriched_trades(
    category: str,
    base_path: str = "data",
    enriched_dir: str = ENRICHED_DIR,
    resolved_only: bool = True,
    mutually_exclusive_only: bool = False,
    rebuild: bool = False,
    max_files: Optional[int] = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Load enriched trades, building them if necessary.
    """
    path = ensure_enriched_trades(
        category=category,
        base_path=base_path,
        enriched_dir=enriched_dir,
        resolved_only=resolved_only,
        mutually_exclusive_only=mutually_exclusive_only,
        rebuild=rebuild,
        max_files=max_files,
        verbose=verbose,
    )
    return load_enriched_category(path)


def get_bucket_table(
    category: str,
    bucket_kind: str = "volume",
    base_path: str = "data",
    enriched_dir: str = ENRICHED_DIR,
    buckets_dir: str = BUCKETS_DIR,
    resolved_only: bool = True,
    mutually_exclusive_only: bool = False,
    rebuild: bool = False,
    max_files: Optional[int] = None,
    n_buckets: int = 50,
    time_freq: str = "1D",
    min_trades_per_market: int = 1,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Load bucket table, building it if necessary.
    """
    path = ensure_bucket_table(
        category=category,
        bucket_kind=bucket_kind,
        base_path=base_path,
        enriched_dir=enriched_dir,
        buckets_dir=buckets_dir,
        resolved_only=resolved_only,
        mutually_exclusive_only=mutually_exclusive_only,
        rebuild=rebuild,
        max_files=max_files,
        n_buckets=n_buckets,
        time_freq=time_freq,
        min_trades_per_market=min_trades_per_market,
        verbose=verbose,
    )
    return load_bucketed_category(path)


def get_feature_table(
    category: str,
    bucket_kind: str = "volume",
    base_path: str = "data",
    enriched_dir: str = ENRICHED_DIR,
    buckets_dir: str = BUCKETS_DIR,
    features_dir: str = FEATURES_DIR,
    resolved_only: bool = True,
    mutually_exclusive_only: bool = False,
    rebuild: bool = False,
    max_files: Optional[int] = None,
    n_buckets: int = 50,
    time_freq: str = "1D",
    min_trades_per_market: int = 1,
    fwd_horizons: tuple[int, ...] = (1, 3, 5),
    lags: tuple[int, ...] = (1,),
    rolling_windows: tuple[int, ...] = (3, 5),
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Load feature table, building the whole dependency chain if necessary.
    """
    path = ensure_feature_table(
        category=category,
        bucket_kind=bucket_kind,
        base_path=base_path,
        enriched_dir=enriched_dir,
        buckets_dir=buckets_dir,
        features_dir=features_dir,
        resolved_only=resolved_only,
        mutually_exclusive_only=mutually_exclusive_only,
        rebuild=rebuild,
        max_files=max_files,
        n_buckets=n_buckets,
        time_freq=time_freq,
        min_trades_per_market=min_trades_per_market,
        fwd_horizons=fwd_horizons,
        lags=lags,
        rolling_windows=rolling_windows,
        verbose=verbose,
    )
    return load_bucket_features_input(path)


if __name__ == "__main__":
    # quick smoke tests

    df_feat = get_feature_table(
        category="companies",
        bucket_kind="volume",
        verbose=True,
    )
    print("\nFeature table loaded:")
    print(df_feat.shape)
    print(df_feat.head())

    df_time = get_feature_table(
        category="companies",
        bucket_kind="time_1d",
        verbose=True,
    )
    print("\nTime-based feature table loaded:")
    print(df_time.shape)
    print(df_time.head())