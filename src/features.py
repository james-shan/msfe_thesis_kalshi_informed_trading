from __future__ import annotations

import os
from typing import Iterable, Sequence

import numpy as np
import pandas as pd


REQUIRED_BUCKET_COLS = {
    "bucket_type",
    "bucket_id",
    "market_ticker",
    "bucket_end_ts",
    "bucket_close_price",
    "VPIN",
    "signed_imbalance",
    "days_to_event",
    "days_to_expiration",
}


# =========================
# Helpers
# =========================

def _require_columns(df: pd.DataFrame, required: set[str], name: str) -> None:
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{name} is missing required columns: {sorted(missing)}")


def _prepare_bucket_df(df: pd.DataFrame) -> pd.DataFrame:
    _require_columns(df, REQUIRED_BUCKET_COLS, "bucket dataframe")

    out = df.copy()
    out["bucket_end_ts"] = pd.to_datetime(out["bucket_end_ts"], utc=True, errors="coerce")

    if "bucket_start_ts" in out.columns:
        out["bucket_start_ts"] = pd.to_datetime(out["bucket_start_ts"], utc=True, errors="coerce")

    out = out.sort_values(["market_ticker", "bucket_id"]).reset_index(drop=True)
    return out


def load_bucket_features_input(path: str) -> pd.DataFrame:
    df = pd.read_parquet(path)
    return _prepare_bucket_df(df)


# =========================
# Feature builders
# =========================

def add_forward_returns(
    df_buckets: pd.DataFrame,
    price_col: str = "bucket_close_price",
    horizons: Sequence[int] = (1, 3, 5),
) -> pd.DataFrame:
    """
    Add forward returns using future bucket close price within each market.

    ret_fwd_h = price_{t+h} / price_t - 1

    This is a target/outcome, not an input feature.
    """
    df = _prepare_bucket_df(df_buckets).copy()

    for h in horizons:
        future_price = df.groupby("market_ticker")[price_col].shift(-h)
        df[f"{price_col}_fwd_{h}"] = future_price
        df[f"ret_fwd_{h}"] = future_price / df[price_col] - 1.0
        df[f"abs_ret_fwd_{h}"] = df[f"ret_fwd_{h}"].abs()

    return df


def add_lagged_features(
    df_buckets: pd.DataFrame,
    cols: Sequence[str] = ("VPIN", "signed_imbalance", "bucket_close_price"),
    lags: Sequence[int] = (1,),
) -> pd.DataFrame:
    """
    Add lagged versions of selected columns within each market.
    """
    df = _prepare_bucket_df(df_buckets).copy()

    for col in cols:
        if col not in df.columns:
            continue
        for lag in lags:
            df[f"{col}_lag{lag}"] = df.groupby("market_ticker")[col].shift(lag)

    return df


def add_rolling_features(
    df_buckets: pd.DataFrame,
    cols: Sequence[str] = ("VPIN", "signed_imbalance"),
    windows: Sequence[int] = (3, 5),
    min_periods: int = 1,
) -> pd.DataFrame:
    """
    Add trailing rolling mean/std features within each market.

    These are backward-looking only.
    """
    df = _prepare_bucket_df(df_buckets).copy()

    for col in cols:
        if col not in df.columns:
            continue

        grouped = df.groupby("market_ticker")[col]

        for w in windows:
            roll_mean = (
                grouped.rolling(window=w, min_periods=min_periods)
                .mean()
                .reset_index(level=0, drop=True)
            )
            roll_std = (
                grouped.rolling(window=w, min_periods=min_periods)
                .std()
                .reset_index(level=0, drop=True)
            )

            df[f"{col}_rollmean_{w}"] = roll_mean
            df[f"{col}_rollstd_{w}"] = roll_std

    return df


def add_price_change_features(
    df_buckets: pd.DataFrame,
    price_col: str = "bucket_close_price",
) -> pd.DataFrame:
    """
    Add within-market backward-looking price change features.
    """
    df = _prepare_bucket_df(df_buckets).copy()

    prev_price = df.groupby("market_ticker")[price_col].shift(1)
    df[f"{price_col}_lag1"] = prev_price
    df["ret_lag_1"] = df[price_col] / prev_price - 1.0

    if "bucket_open_price" in df.columns:
        df["bucket_ret_oc"] = df["bucket_close_price"] / df["bucket_open_price"] - 1.0

    return df


def add_time_to_event_bins(
    df_buckets: pd.DataFrame,
    edges: Sequence[float] = (0, 1, 7, 30, 90, 365, np.inf),
    source_col: str = "days_to_event",
    label_prefix: str = "tevent",
) -> pd.DataFrame:
    """
    Add categorical time-to-event bins.

    Example labels:
      tevent_0_1d
      tevent_1_7d
      tevent_7_30d
      ...
    """
    df = _prepare_bucket_df(df_buckets).copy()

    vals = df[source_col].clip(lower=0)

    labels = []
    for i in range(len(edges) - 1):
        lo = edges[i]
        hi = edges[i + 1]
        if np.isinf(hi):
            labels.append(f"{label_prefix}_{int(lo)}plus_d")
        else:
            labels.append(f"{label_prefix}_{int(lo)}_{int(hi)}d")

    df[f"{source_col}_bin"] = pd.cut(
        vals,
        bins=edges,
        labels=labels,
        include_lowest=True,
        right=False,
    )

    return df


def add_all_basic_features(
    df_buckets: pd.DataFrame,
    fwd_horizons: Sequence[int] = (1, 3, 5),
    lag_cols: Sequence[str] = ("VPIN", "signed_imbalance", "bucket_close_price"),
    lags: Sequence[int] = (1,),
    rolling_cols: Sequence[str] = ("VPIN", "signed_imbalance"),
    rolling_windows: Sequence[int] = (3, 5),
) -> pd.DataFrame:
    """
    One-stop helper for the first-pass reusable feature set.
    """
    df = _prepare_bucket_df(df_buckets)

    df = add_forward_returns(df, horizons=fwd_horizons)
    df = add_lagged_features(df, cols=lag_cols, lags=lags)
    df = add_rolling_features(df, cols=rolling_cols, windows=rolling_windows)
    df = add_price_change_features(df)
    df = add_time_to_event_bins(df)

    return df


# =========================
# Save helpers
# =========================

def save_featured_category(
    df_features: pd.DataFrame,
    category: str,
    feature_kind: str,
    output_dir: str = "output/features",
) -> str:
    """
    Example paths:
      output/features/volume/companies.parquet
      output/features/time_1d/companies.parquet
    """
    feature_dir = os.path.join(output_dir, feature_kind)
    os.makedirs(feature_dir, exist_ok=True)
    path = os.path.join(feature_dir, f"{category}.parquet")
    df_features.to_parquet(path, index=False)
    return path


def build_and_save_basic_features_for_category(
    category: str,
    bucket_kind: str,
    buckets_input_dir: str = "output/buckets",
    output_dir: str = "output/features",
    fwd_horizons: Sequence[int] = (1, 3, 5),
    lags: Sequence[int] = (1,),
    rolling_windows: Sequence[int] = (3, 5),
) -> tuple[pd.DataFrame, str]:
    input_path = os.path.join(buckets_input_dir, bucket_kind, f"{category}.parquet")
    df = load_bucket_features_input(input_path)

    feats = add_all_basic_features(
        df_buckets=df,
        fwd_horizons=fwd_horizons,
        lags=lags,
        rolling_windows=rolling_windows,
    )

    path = save_featured_category(
        df_features=feats,
        category=category,
        feature_kind=bucket_kind,
        output_dir=output_dir,
    )
    return feats, path


if __name__ == "__main__":
    feats, path = build_and_save_basic_features_for_category(
        category="companies",
        bucket_kind="volume",
    )
    print(feats.head())
    print(feats.shape)
    print("Saved to:", path)