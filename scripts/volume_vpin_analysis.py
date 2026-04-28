"""
Volume-time VPIN analysis across categories.

For each contract, this script:
- sorts trades chronologically,
- builds N equal-volume buckets over the contract's total traded volume,
- computes a VPIN-style imbalance per bucket,
then aggregates bucket-level VPINs by category and bucket index,
and plots mean VPIN vs volume bucket position for each category.

Run from the project root (Thesis/):
    python scripts/volume_vpin_analysis.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============== CONFIG ==============
BASE_PATH = "data"         # project-relative root containing trades/ and events_metadata.csv
TRADES_SUBDIR = "trades"   # subfolder under BASE_PATH where category dirs live
CATEGORIES = [
    "climate and weather", "companies", "economics", "elections",
    "entertainment", "financials", "health", "mentions", "politics",
    "science and technology", "social", "sports", "transportation", "world",
]
N_VOLUME_BUCKETS = 50
MIN_TRADES_PER_CONTRACT = 20  # skip very thin contracts
# ====================================


def load_trades(parquet_path):
    """Load a trades parquet and return a DataFrame, or None on failure."""
    if not os.path.exists(parquet_path):
        return None
    try:
        df = pd.read_parquet(parquet_path)
    except Exception:
        return None
    needed_cols = {"market_ticker", "ts", "size", "side"}
    if df.empty or not needed_cols.issubset(df.columns):
        return None
    return df


def build_volume_buckets_for_contract(df, n_buckets):
    """
    For a single contract (one market_ticker), build equal-volume buckets
    and compute VPIN per bucket.

    VPIN_bucket = |buy_volume - sell_volume| / bucket_volume
    """
    if df["market_ticker"].nunique() != 1:
        raise ValueError("build_volume_buckets_for_contract expects a single market_ticker.")

    df = df.sort_values("ts").copy()
    df["_cum_volume"] = df["size"].cumsum()
    total_vol = df["_cum_volume"].iloc[-1]
    if total_vol <= 0:
        return pd.DataFrame()

    # Volume fraction from 0 to 1
    df["_vol_frac"] = df["_cum_volume"] / total_vol

    # Assign each trade to a volume bucket index 0..n_buckets-1
    bucket_idx = np.floor(df["_vol_frac"] * n_buckets).astype(int)
    bucket_idx = bucket_idx.clip(0, n_buckets - 1)
    df["_vol_bucket"] = bucket_idx

    df["_buy_size"] = df["size"].where(df["side"] == "yes", 0.0)
    df["_sell_size"] = df["size"].where(df["side"] == "no", 0.0)

    gb = df.groupby("_vol_bucket")
    agg = gb.agg(
        bucket_volume=("size", "sum"),
        buy_volume=("_buy_size", "sum"),
        sell_volume=("_sell_size", "sum"),
        vol_frac_min=("_vol_frac", "min"),
        vol_frac_max=("_vol_frac", "max"),
    ).reset_index()

    agg["VPIN"] = (agg["buy_volume"] - agg["sell_volume"]).abs() / agg["bucket_volume"].replace(
        {0: np.nan}
    )
    agg["vol_frac_mid"] = 0.5 * (agg["vol_frac_min"] + agg["vol_frac_max"])

    agg = agg.rename(columns={"_vol_bucket": "volume_bucket"})
    return agg[["volume_bucket", "bucket_volume", "buy_volume", "sell_volume", "VPIN", "vol_frac_mid"]]


def run_volume_vpin_analysis(
    base_path=None,
    categories=None,
    trades_subdir=None,
):
    """
    Process all contracts in selected categories, build volume buckets,
    and aggregate VPIN by category × volume_bucket.

    Returns
    -------
    df_all_buckets : bucket-level DataFrame across all contracts
    df_agg         : aggregated VPIN by category × volume_bucket
    """
    base_path = base_path or BASE_PATH
    categories = categories or CATEGORIES
    trades_subdir = trades_subdir if trades_subdir is not None else TRADES_SUBDIR

    # Optionally load events metadata to infer available categories
    events_path = os.path.join(base_path, "events_metadata.csv")
    df_events = pd.read_csv(events_path) if os.path.exists(events_path) else None

    trades_base = os.path.join(base_path, trades_subdir) if trades_subdir else base_path
    if os.path.exists(trades_base):
        available_cats = [
            d
            for d in os.listdir(trades_base)
            if os.path.isdir(os.path.join(trades_base, d)) and not d.startswith(".")
        ]
    elif df_events is not None:
        available_cats = df_events["category"].unique().tolist()
    else:
        available_cats = []

    cats_to_use = [c for c in categories if c in available_cats]
    if not cats_to_use:
        cats_to_use = available_cats[:5]

    all_buckets = []

    print("Starting volume-time VPIN analysis...")
    print("Base path:", base_path)
    print("Categories to use:", cats_to_use)

    for cat in cats_to_use:
        cat_dir = os.path.join(trades_base, cat)
        if not os.path.isdir(cat_dir):
            print("  [skip] Category folder not found:", cat_dir)
            continue
        parquet_files = [f for f in os.listdir(cat_dir) if f.endswith(".parquet")]
        print("  Processing category", cat, "- found", len(parquet_files), "parquet files")

        for i, pf in enumerate(parquet_files, start=1):
            path = os.path.join(cat_dir, pf)
            df_trades = load_trades(path)
            if df_trades is None or len(df_trades) < MIN_TRADES_PER_CONTRACT:
                continue

            # One parquet file may hold multiple market_tickers; process each separately
            for mt, df_m in df_trades.groupby("market_ticker"):
                if len(df_m) < MIN_TRADES_PER_CONTRACT:
                    continue
                buckets = build_volume_buckets_for_contract(df_m, N_VOLUME_BUCKETS)
                if buckets.empty:
                    continue
                buckets["market_ticker"] = mt
                buckets["category"] = cat
                all_buckets.append(buckets)
        print("  Finished category", cat)

    if not all_buckets:
        print("No volume-bucket data found. Check BASE_PATH and that parquet files exist.")
        return pd.DataFrame(), pd.DataFrame()

    df_all = pd.concat(all_buckets, ignore_index=True)

    # Volume-weighted VPIN: sum(VPIN * bucket_volume) / sum(bucket_volume)
    df_all["_vpin_x_vol"] = df_all["VPIN"] * df_all["bucket_volume"]

    df_agg = (
        df_all.groupby(["category", "volume_bucket"])
        .agg(
            mean_VPIN=("VPIN", "mean"),
            sum_bucket_volume=("bucket_volume", "sum"),
            sum_vpin_x_vol=("_vpin_x_vol", "sum"),
            median_VPIN=("VPIN", "median"),
            n_buckets=("VPIN", "count"),
            n_markets=("market_ticker", "nunique"),
            mean_vol_frac_mid=("vol_frac_mid", "mean"),
        )
        .reset_index()
    )
    df_agg["mean_VPIN_vw"] = df_agg["sum_vpin_x_vol"] / df_agg["sum_bucket_volume"].replace(0, np.nan)

    return df_all, df_agg


def plot_volume_vpin(df_agg, save_path=None, exclude_categories=None):
    """
    Plot equal-weighted and volume-weighted mean VPIN vs volume bucket (two subplots).

    Lines only (no markers). Pass exclude_categories as a list to omit those names.
    """
    if df_agg.empty:
        print("No aggregated data to plot.")
        return

    df_plot = df_agg.copy()
    if exclude_categories:
        ex = {c.lower() for c in exclude_categories}
        df_plot = df_plot[~df_plot["category"].str.lower().isin(ex)].copy()
    if df_plot.empty:
        print("No aggregated data to plot after excluding categories.")
        return

    categories = sorted(df_plot["category"].unique())
    n_cat = len(categories)
    cmap_cat = plt.cm.get_cmap("tab20", max(n_cat, 2))
    color_by_cat = {cat: cmap_cat(i) for i, cat in enumerate(categories)}

    # Highlight a few categories; fade the rest for readability
    highlight_categories = {"mentions", "climate and weather", "financials", "entertainment", "sports"}
    alpha_highlight = 0.9
    alpha_faint = 0.32

    fig, (ax_ew, ax_vw) = plt.subplots(1, 2, figsize=(14, 6), sharex=True, sharey=True)
    legend_kwargs = dict(
        loc="lower right", fontsize=7, framealpha=0.92,
        borderpad=0.35, labelspacing=0.35, handlelength=1.6,
    )

    for cat in categories:
        d = df_plot[df_plot["category"] == cat].sort_values("volume_bucket")
        x = d["volume_bucket"].to_numpy() + 1  # 1-indexed bucket number
        y_ew = d["mean_VPIN"].to_numpy()
        y_vw = d["mean_VPIN_vw"].to_numpy()
        color = color_by_cat[cat]
        is_highlight = cat.lower() in highlight_categories
        lw = 1.8
        line_alpha = alpha_highlight if is_highlight else alpha_faint
        z = 6 if is_highlight else 1

        ax_ew.plot(x, y_ew, linestyle="-", linewidth=lw, alpha=line_alpha, color=color, label=cat, zorder=z)
        ax_vw.plot(x, y_vw, linestyle="-", linewidth=lw, alpha=line_alpha, color=color, label=cat, zorder=z)

    for ax, title in [(ax_ew, "Equal-weighted (per contract)"), (ax_vw, "Volume-weighted (market)")]:
        ax.set_xlabel("Volume bucket (1 to {})".format(N_VOLUME_BUCKETS))
        ax.set_ylabel("Mean VPIN")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1.05)
        ax.legend(**legend_kwargs)

    fig.suptitle("VPIN over volume buckets by category", fontsize=12, y=1.02)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def main():
    os.makedirs("output", exist_ok=True)

    df_all, df_agg = run_volume_vpin_analysis()
    if df_agg.empty:
        return

    print("=== Bucket-level data (sample) ===")
    print(df_all.head(10))
    print("\n=== Aggregated VPIN by category × volume_bucket ===")
    print(df_agg.head(20))

    df_all.to_csv("output/volume_vpin_buckets_raw.csv", index=False)
    df_agg.to_csv("output/volume_vpin_by_category.csv", index=False)
    print("\nSaved: output/volume_vpin_buckets_raw.csv, output/volume_vpin_by_category.csv")

    plot_volume_vpin(df_agg, save_path="output/volume_vpin_by_category.png")


if __name__ == "__main__":
    main()
