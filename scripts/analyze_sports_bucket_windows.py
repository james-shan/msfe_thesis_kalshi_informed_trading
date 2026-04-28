#!/usr/bin/env python3
"""
Analyze sports category bucket windows:
  1) first 45 buckets (by sorted bucket_id within each market)
  2) last 5 buckets

For each window, compute distributions of:
  - next 1 bucket return (ret_fwd_bucket_1)
  - next 2 bucket return (ret_fwd_bucket_2)

Outputs (written to --out-dir, default: output/vpin_by_category/sports/):
  - sports_window_forward_violin.png
  - sports_window_forward_errorbar.png
  - sports_window_forward_summary.csv

Run from the project root (Thesis/):
    python scripts/analyze_sports_bucket_windows.py
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Iterable

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


WINDOW_LAST5 = "last_5_buckets"
WINDOW_FIRST45 = "first_45_buckets"
WINDOW_ORDER = [WINDOW_FIRST45, WINDOW_LAST5]
HORIZONS = [1, 2]


def _maybe_tqdm(iterable: Iterable[Any], *, enabled: bool, **kwargs: Any) -> Iterable[Any]:
    if not enabled:
        return iterable
    try:
        from tqdm import tqdm

        return tqdm(iterable, **kwargs)
    except ImportError:
        return iterable


def _ensure_columns(df: pd.DataFrame, required: list[str], label: str) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{label} missing required columns: {missing}")


def build_window_rows(vpin_df: pd.DataFrame, *, show_progress: bool = True) -> pd.DataFrame:
    required = [
        "event_ticker",
        "market_ticker",
        "bucket_id",
        "ret_fwd_bucket_1",
        "ret_fwd_bucket_2",
    ]
    _ensure_columns(vpin_df, required, "vpin_df")

    # Define bucket windows at the market level.
    group_cols = ["market_ticker"]

    rows: list[dict] = []
    grouped = vpin_df.groupby(group_cols, sort=False, dropna=False)
    iterator = _maybe_tqdm(
        grouped,
        enabled=show_progress,
        total=grouped.ngroups,
        desc="build_window_rows",
        unit="grp",
    )
    for key, sub in iterator:
        sub = sub.copy()
        sub["bucket_id"] = pd.to_numeric(sub["bucket_id"], errors="coerce")
        sub = sub[np.isfinite(sub["bucket_id"])].sort_values("bucket_id").reset_index(drop=True)
        n = len(sub)
        if n == 0:
            continue

        # First 45 buckets by row order after sort (or fewer if n < 45).
        idx_first45 = np.arange(0, min(45, n), dtype=int)

        # Last 5 buckets (or fewer if event has <5 buckets).
        idx_last5 = np.arange(max(0, n - 5), n, dtype=int)

        for window_name, idxs in (
            (WINDOW_FIRST45, idx_first45),
            (WINDOW_LAST5, idx_last5),
        ):
            if idxs.size == 0:
                continue
            chunk = sub.iloc[idxs]
            for _, r in chunk.iterrows():
                for h in HORIZONS:
                    ret_col = f"ret_fwd_bucket_{h}"
                    ret_val = pd.to_numeric(r.get(ret_col), errors="coerce")
                    if not np.isfinite(ret_val):
                        continue
                    rows.append(
                        {
                            "event_ticker": r["event_ticker"],
                            "window": window_name,
                            "horizon": h,
                            "bucket_id": int(r["bucket_id"]),
                            "return": float(ret_val),
                        }
                    )

    return pd.DataFrame(rows)


def summary_stats(rows_df: pd.DataFrame) -> pd.DataFrame:
    out_rows: list[dict] = []
    for window in WINDOW_ORDER:
        for h in HORIZONS:
            vals = rows_df.loc[
                (rows_df["window"] == window) & (rows_df["horizon"] == h), "return"
            ].to_numpy(dtype=float)
            vals = vals[np.isfinite(vals)]
            n = int(vals.size)
            if n == 0:
                out_rows.append(
                    {
                        "window": window,
                        "horizon": h,
                        "n_obs": 0,
                        "mean": np.nan,
                        "std": np.nan,
                        "se": np.nan,
                        "ci95_half_width": np.nan,
                    }
                )
                continue

            mean = float(np.mean(vals))
            std = float(np.std(vals, ddof=1)) if n > 1 else 0.0
            se = float(std / np.sqrt(n)) if n > 1 else 0.0
            ci95 = 1.96 * se
            out_rows.append(
                {
                    "window": window,
                    "horizon": h,
                    "n_obs": n,
                    "mean": mean,
                    "std": std,
                    "se": se,
                    "ci95_half_width": ci95,
                }
            )
    return pd.DataFrame(out_rows)


def plot_violin(rows_df: pd.DataFrame, out_path: Path, trade_category: str = "sports") -> None:
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    ax.axhline(0.0, color="gray", linestyle="--", linewidth=0.9)

    width = 0.22
    centers = {1: 1.0, 2: 2.0}
    offsets = {WINDOW_FIRST45: -0.13, WINDOW_LAST5: 0.13}
    colors = {WINDOW_FIRST45: "C0", WINDOW_LAST5: "C1"}

    plotted_any = False
    for window in WINDOW_ORDER:
        for h in HORIZONS:
            vals = rows_df.loc[
                (rows_df["window"] == window) & (rows_df["horizon"] == h), "return"
            ].to_numpy(dtype=float)
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                continue
            plotted_any = True
            pos = centers[h] + offsets[window]
            vparts = ax.violinplot(
                [vals],
                positions=[pos],
                widths=width,
                showmeans=True,
                showextrema=False,
                showmedians=False,
            )
            for body in vparts["bodies"]:
                body.set_facecolor(colors[window])
                body.set_edgecolor("black")
                body.set_alpha(0.55)
            if "cmeans" in vparts:
                vparts["cmeans"].set_color("black")
                vparts["cmeans"].set_linewidth(1.0)

    ax.set_xticks([1, 2])
    ax.set_xticklabels(["Forward 1 bucket", "Forward 2 buckets"])
    ax.set_xlabel("Forward return horizon")
    ax.set_ylabel("Bucket-level forward return")
    ax.set_title(f"{trade_category}: first 45 vs last 5 bucket return distributions")
    ax.grid(True, alpha=0.3)

    handles = [
        plt.Line2D([0], [0], color=colors[WINDOW_FIRST45], lw=6, alpha=0.55),
        plt.Line2D([0], [0], color=colors[WINDOW_LAST5], lw=6, alpha=0.55),
    ]
    ax.legend(handles, ["First 45", "Last 5"], loc="best", fontsize=9)

    if not plotted_any:
        ax.text(
            0.5,
            0.5,
            "No finite returns available for violin plot.",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=10,
        )

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_errorbar(summary_df: pd.DataFrame, out_path: Path, trade_category: str = "sports") -> None:
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    ax.axhline(0.0, color="gray", linestyle="--", linewidth=0.9)

    x = np.array([1.0, 2.0], dtype=float)
    styles = {
        WINDOW_FIRST45: {"color": "C0", "label": "First 45"},
        WINDOW_LAST5: {"color": "C1", "label": "Last 5"},
    }

    for window in WINDOW_ORDER:
        sub = summary_df[summary_df["window"] == window].sort_values("horizon")
        y = sub["mean"].to_numpy(dtype=float)
        yerr = sub["ci95_half_width"].to_numpy(dtype=float)
        ok = np.isfinite(y) & np.isfinite(yerr)
        if not ok.any():
            continue
        ax.errorbar(
            x[ok],
            y[ok],
            yerr=yerr[ok],
            fmt="o-",
            capsize=3,
            elinewidth=1.2,
            markersize=5,
            **styles[window],
        )

    ax.set_xticks([1, 2])
    ax.set_xticklabels(["Forward 1 bucket", "Forward 2 buckets"])
    ax.set_xlabel("Forward return horizon")
    ax.set_ylabel("Mean return +/- 95% CI")
    ax.set_title(f"{trade_category}: first 45 vs last 5 mean forward returns")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    # Resolve paths relative to the project root (parent of this scripts/ directory)
    project_root = Path(__file__).resolve().parent.parent
    default_input_dir = project_root / "output" / "vpin_by_category" / "sports"

    parser = argparse.ArgumentParser(
        description="Analyze first 45 vs last 5 bucket forward returns for sports category."
    )
    parser.add_argument(
        "--vpin-csv",
        type=Path,
        default=default_input_dir / "vpin_df.csv",
        help="Path to vpin_df.csv",
    )
    parser.add_argument(
        "--vw-csv",
        type=Path,
        default=default_input_dir / "vw_fwd_table.csv",
        help="Path to vw_fwd_table.csv (used for event universe checks)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=default_input_dir,
        help="Output directory for plots and summary",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable tqdm progress bar (groupby over events/markets)",
    )
    args = parser.parse_args()
    show_progress = not args.no_progress

    print(f"Loading {args.vpin_csv} ...", flush=True)
    vpin_df = pd.read_csv(args.vpin_csv)
    print(f"Loading {args.vw_csv} ...", flush=True)
    vw_df = pd.read_csv(args.vw_csv)
    _ensure_columns(vw_df, ["event_ticker"], "vw_fwd_table")

    rows_df = build_window_rows(vpin_df, show_progress=show_progress)
    if rows_df.empty:
        raise ValueError("No finite ret_fwd_bucket_1/2 values found after window filtering.")

    # Keep only events present in vw_fwd_table (ensures both inputs are used consistently).
    valid_events = set(vw_df["event_ticker"].astype(str))
    rows_df = rows_df[rows_df["event_ticker"].astype(str).isin(valid_events)].copy()
    if rows_df.empty:
        raise ValueError("No rows left after intersecting with vw_fwd_table event_ticker.")

    print("Computing summary stats ...", flush=True)
    summary_df = summary_stats(rows_df)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.out_dir / "sports_window_forward_summary.csv"
    violin_path = args.out_dir / "sports_window_forward_violin.png"
    errorbar_path = args.out_dir / "sports_window_forward_errorbar.png"

    summary_df.to_csv(summary_path, index=False)
    print("Plotting violin ...", flush=True)
    plot_violin(rows_df, violin_path, trade_category="sports")
    print("Plotting errorbar ...", flush=True)
    plot_errorbar(summary_df, errorbar_path, trade_category="sports")

    print(f"Wrote summary: {summary_path}")
    print(f"Wrote violin:  {violin_path}")
    print(f"Wrote error:   {errorbar_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
