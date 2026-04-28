#!/usr/bin/env python3
"""
Run VPIN + forward-bucket returns for every category under data/trades.

For each subfolder (e.g. economics, financials), loads all *.parquet files,
computes vpin_df and vw_fwd_table, saves CSVs and a category pooled-return plot.

Run from the project root (Thesis/):
    python scripts/run_all_trade_categories.py

Optional:
    python scripts/run_all_trade_categories.py --output-dir output/vpin_runs
    python scripts/run_all_trade_categories.py --categories economics financials
    python scripts/run_all_trade_categories.py --no-progress

Progress bars use tqdm (pip install tqdm / conda install tqdm).

Requires pyarrow or fastparquet for Parquet I/O (see requirements.txt).
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from tqdm.auto import tqdm

    _HAVE_TQDM = True
except ImportError:
    _HAVE_TQDM = False

    def tqdm(iterable=None, **kwargs):
        """Fallback when tqdm is not installed."""
        return iterable if iterable is not None else range(0)

# Headless plotting
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Defaults (match notebook fwd_retrun_analysis.ipynb)
# ---------------------------------------------------------------------------

N_BUCKETS = 50
FWD_HORIZONS = tuple(range(1, 11))


def _check_parquet_engine() -> int:
    """Exit 1 if pandas cannot read Parquet (no pyarrow / fastparquet)."""
    if importlib.util.find_spec("pyarrow") is not None:
        return 0
    if importlib.util.find_spec("fastparquet") is not None:
        return 0
    print(
        "ERROR: No Parquet engine installed. Pandas needs pyarrow or fastparquet.\n"
        "\n"
        "  conda activate myenv\n"
        "  conda install pyarrow\n"
        "  # or:  pip install pyarrow\n"
        "\n"
        "Without this, every .parquet file is skipped and outputs are empty.\n"
        "See requirements.txt in this folder.",
        file=sys.stderr,
    )
    return 1

_VPIN_OUT_COLUMNS = [
    "event_ticker",
    "market_ticker",
    "bucket_id",
    "n_trades",
    "buy_volume",
    "sell_volume",
    "yes_px_vol",
    "no_px_vol",
    "bucket_start_ts",
    "bucket_end_ts",
    "bucket_volume",
    "bucket_yes_vwap",
    "bucket_no_vwap",
    "signed_imbalance",
    "VPIN",
]


def vpin_by_equal_volume_buckets(
    trades: pd.DataFrame,
    n_buckets: int = N_BUCKETS,
    *,
    progress: bool = True,
    label: str = "",
) -> pd.DataFrame:
    required = {
        "ts",
        "event_ticker",
        "market_ticker",
        "side",
        "size",
        "trade_id",
        "price",
        "no_price",
    }
    missing = required - set(trades.columns)
    if missing:
        raise ValueError(f"trades missing columns: {sorted(missing)}")

    if trades.empty:
        return pd.DataFrame(columns=_VPIN_OUT_COLUMNS)

    df = trades.copy()
    df["ts"] = pd.to_datetime(df["ts"], utc=True, errors="coerce")
    df["side"] = df["side"].astype(str).str.lower().str.strip()
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["no_price"] = pd.to_numeric(df["no_price"], errors="coerce")
    df["no_px"] = df["no_price"] / 100.0

    gcols = ["event_ticker", "market_ticker"]
    chunks = []

    _gb = df.groupby(gcols, sort=False)
    _markets = tqdm(
        _gb,
        total=_gb.ngroups,
        desc=f"{label} VPIN markets".strip(),
        unit="mkt",
        disable=not progress,
    )

    for key, sub in _markets:
        sub = sub.sort_values(["ts", "trade_id"], na_position="last")
        event_ticker, market_ticker = key
        V = int(sub["size"].sum())
        if V == 0:
            continue

        base = V // n_buckets
        extra = V % n_buckets
        caps = [base + (1 if i < extra else 0) for i in range(n_buckets)]

        b_idx = 0
        filled = 0

        for _, r in sub.iterrows():
            rem = int(r["size"])
            is_buy = r["side"] == "yes"
            tid = r["trade_id"]
            ts = r["ts"]
            px_yes = float(r["price"])
            px_no = float(r["no_px"])

            while rem > 0:
                while b_idx < n_buckets and caps[b_idx] == 0:
                    b_idx += 1
                    filled = 0
                if b_idx >= n_buckets:
                    raise RuntimeError(
                        f"volume split exceeded buckets for {market_ticker}"
                    )

                cap = caps[b_idx]
                room = cap - filled
                take = min(rem, room)
                if take <= 0:
                    b_idx += 1
                    filled = 0
                    continue

                chunks.append(
                    {
                        "event_ticker": event_ticker,
                        "market_ticker": market_ticker,
                        "bucket_id": b_idx,
                        "trade_id": tid,
                        "ts": ts,
                        "buy_chunk": take if is_buy else 0,
                        "sell_chunk": take if not is_buy else 0,
                        "yes_px_vol": take * px_yes,
                        "no_px_vol": take * px_no,
                    }
                )
                rem -= take
                filled += take
                if filled >= cap:
                    b_idx += 1
                    filled = 0

    if not chunks:
        return pd.DataFrame(columns=_VPIN_OUT_COLUMNS)

    ch = pd.DataFrame(chunks)
    agg = (
        ch.groupby(gcols + ["bucket_id"], as_index=False)
        .agg(
            n_trades=("trade_id", "nunique"),
            buy_volume=("buy_chunk", "sum"),
            sell_volume=("sell_chunk", "sum"),
            yes_px_vol=("yes_px_vol", "sum"),
            no_px_vol=("no_px_vol", "sum"),
            bucket_start_ts=("ts", "min"),
            bucket_end_ts=("ts", "max"),
        )
        .sort_values(gcols + ["bucket_id"])
        .reset_index(drop=True)
    )
    agg["bucket_volume"] = agg["buy_volume"] + agg["sell_volume"]

    vol = agg["bucket_volume"].replace(0, np.nan)
    agg["bucket_yes_vwap"] = agg["yes_px_vol"] / vol
    agg["bucket_no_vwap"] = agg["no_px_vol"] / vol

    agg["signed_imbalance"] = (agg["buy_volume"] - agg["sell_volume"]) / vol
    agg["VPIN"] = agg["signed_imbalance"].abs()
    return agg


def add_forward_bucket_returns(
    vpin: pd.DataFrame, horizons: tuple[int, ...] = FWD_HORIZONS
) -> pd.DataFrame:
    if vpin.empty:
        out = vpin.copy()
        out["entry_yes_equiv"] = np.nan
        out["entry_side"] = pd.Series(dtype="object")
        out["entry_px"] = np.nan
        for h in horizons:
            out[f"ret_fwd_bucket_{h}"] = np.nan
            out[f"exit_yes_vwap_fwd_{h}"] = np.nan
            out[f"exit_no_vwap_fwd_{h}"] = np.nan
            out[f"exit_px_fwd_{h}"] = np.nan
        return out

    out = vpin.sort_values(
        ["event_ticker", "market_ticker", "bucket_id"]
    ).reset_index(drop=True)
    gcols = ["event_ticker", "market_ticker"]
    long_mask = out["signed_imbalance"] > 0
    no_mask = out["signed_imbalance"] < 0
    dir_mask = long_mask | no_mask
    entry_yes = out["bucket_yes_vwap"].to_numpy(dtype=float, copy=False)
    entry_no = out["bucket_no_vwap"].to_numpy(dtype=float, copy=False)

    # Backward-compatible column used by existing analysis code:
    # YES buckets -> YES entry price; NO buckets -> converted NO entry as 1 - no_px.
    entry_yes_equiv = np.full(len(out), np.nan, dtype=float)
    entry_yes_equiv[long_mask.to_numpy()] = entry_yes[long_mask.to_numpy()]
    entry_yes_equiv[no_mask.to_numpy()] = 1.0 - entry_no[no_mask.to_numpy()]
    out["entry_yes_equiv"] = entry_yes_equiv

    # Explicit entry metadata for direction-aware analysis.
    entry_side = np.full(len(out), "", dtype=object)
    entry_side[long_mask.to_numpy()] = "yes"
    entry_side[no_mask.to_numpy()] = "no"
    out["entry_side"] = entry_side

    entry_px = np.full(len(out), np.nan, dtype=float)
    entry_px[long_mask.to_numpy()] = entry_yes[long_mask.to_numpy()]
    entry_px[no_mask.to_numpy()] = entry_no[no_mask.to_numpy()]
    out["entry_px"] = entry_px

    for h in horizons:
        exit_px = out.groupby(gcols, sort=False)["bucket_yes_vwap"].shift(-h)
        exit_no_px = out.groupby(gcols, sort=False)["bucket_no_vwap"].shift(-h)
        col = f"ret_fwd_bucket_{h}"
        ret = np.full(len(out), np.nan, dtype=float)
        x_yes = exit_px.to_numpy(dtype=float)
        x_no = exit_no_px.to_numpy(dtype=float)
        e = entry_px

        # Long YES buckets: return on YES price.
        valid_yes = long_mask.to_numpy() & np.isfinite(e) & np.isfinite(x_yes)
        ret[valid_yes] = (x_yes[valid_yes] - e[valid_yes]) / e[valid_yes]
        # Long NO buckets: return on NO price (no shorting).
        valid_no = no_mask.to_numpy() & np.isfinite(e) & np.isfinite(x_no)
        ret[valid_no] = (x_no[valid_no] - e[valid_no]) / e[valid_no]
        out[col] = ret
        out[f"exit_yes_vwap_fwd_{h}"] = exit_px
        out[f"exit_no_vwap_fwd_{h}"] = exit_no_px
        out[f"exit_px_fwd_{h}"] = np.where(long_mask.to_numpy(), x_yes, x_no)

    return out


def event_volume_weighted_fwd_returns(
    vpin: pd.DataFrame,
    event_ticker: str,
    horizons: tuple[int, ...] = FWD_HORIZONS,
) -> dict[int, float]:
    sub = vpin[vpin["event_ticker"] == event_ticker]
    out: dict[int, float] = {}
    for h in horizons:
        col = f"ret_fwd_bucket_{h}"
        r = sub[col].to_numpy(dtype=float)
        w = sub["bucket_volume"].to_numpy(dtype=float)
        mask = np.isfinite(r) & np.isfinite(w) & (w > 0)
        if not mask.any():
            out[h] = np.nan
        else:
            out[h] = float(np.average(r[mask], weights=w[mask]))
    return out


def all_events_vw_fwd_table(
    vpin: pd.DataFrame, horizons: tuple[int, ...] = FWD_HORIZONS
) -> pd.DataFrame:
    cols = ["event_ticker", "total_bucket_volume"] + [
        f"vw_ret_fwd_{h}" for h in horizons
    ]
    if vpin.empty:
        return pd.DataFrame(columns=cols)
    rows = []
    for ev in vpin["event_ticker"].unique():
        vw = event_volume_weighted_fwd_returns(vpin, ev, horizons)
        sub = vpin[vpin["event_ticker"] == ev]
        row = {
            "event_ticker": ev,
            "total_bucket_volume": float(sub["bucket_volume"].sum()),
        }
        row.update({f"vw_ret_fwd_{h}": vw[h] for h in horizons})
        rows.append(row)
    return pd.DataFrame(rows)


def category_vw_from_events_table(
    events_df: pd.DataFrame, horizons: tuple[int, ...] = FWD_HORIZONS
) -> dict[int, float]:
    if events_df.empty or "total_bucket_volume" not in events_df.columns:
        return {h: np.nan for h in horizons}
    w = events_df["total_bucket_volume"].to_numpy(dtype=float)
    out: dict[int, float] = {}
    for h in horizons:
        col = f"vw_ret_fwd_{h}"
        r = events_df[col].to_numpy(dtype=float)
        mask = np.isfinite(r) & np.isfinite(w) & (w > 0)
        if not mask.any():
            out[h] = np.nan
        else:
            out[h] = float(np.average(r[mask], weights=w[mask]))
    return out


def load_category_trades(
    category_dir: Path,
    *,
    progress: bool = True,
    label: str = "",
) -> pd.DataFrame:
    paths = sorted(category_dir.glob("*.parquet"))
    if not paths:
        return pd.DataFrame()

    parts: list[pd.DataFrame] = []
    desc = f"{label} parquet".strip() or "parquet"
    for p in tqdm(paths, desc=desc, unit="file", disable=not progress):
        try:
            parts.append(pd.read_parquet(p))
        except Exception as e:
            print(f"    Skipping {p.name}: {e!r}", file=sys.stderr)

    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


def plot_category_forward_returns(
    trade_category: str,
    category_vw: dict[int, float],
    horizons: tuple[int, ...] = FWD_HORIZONS,
) -> plt.Figure:
    xs = list(horizons)
    ys = [category_vw[h] for h in xs]

    fig, ax = plt.subplots(figsize=(6.5, 4))
    _y = np.asarray(ys, dtype=float)
    _ok = np.isfinite(_y)

    ax.set_xticks(xs)
    ax.set_xlabel("Forward buckets (h)")
    ax.set_ylabel("Volume-weighted yes-equiv return")
    ax.set_title(f"{trade_category}: VW forward returns (pooled contracts)")
    ax.axhline(0.0, color="gray", linewidth=0.9, linestyle="--")

    if not _ok.any():
        ax.text(
            0.5,
            0.5,
            "No finite pooled forward returns\n(empty data or all NaN per horizon).",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=10,
        )
    else:
        ax.plot(
            xs,
            ys,
            marker="o",
            color="C0",
            label=f"{trade_category} (VW across contracts)",
        )
        ax.legend(loc="best", fontsize=9)
        lo, hi = float(np.min(_y[_ok])), float(np.max(_y[_ok]))
        if lo < 0:
            m = max(abs(lo), abs(hi))
            if m > 0:
                ax.set_ylim(-m * 1.05, m * 1.05)

    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def _event_horizon_arrays(
    events_df: pd.DataFrame, horizons: tuple[int, ...] = FWD_HORIZONS
) -> dict[int, np.ndarray]:
    out: dict[int, np.ndarray] = {}
    for h in horizons:
        col = f"vw_ret_fwd_{h}"
        if col not in events_df.columns:
            out[h] = np.array([], dtype=float)
            continue
        vals = pd.to_numeric(events_df[col], errors="coerce").to_numpy(dtype=float)
        out[h] = vals[np.isfinite(vals)]
    return out


def plot_category_forward_error_bars(
    trade_category: str,
    events_df: pd.DataFrame,
    horizons: tuple[int, ...] = FWD_HORIZONS,
) -> plt.Figure:
    by_h = _event_horizon_arrays(events_df, horizons)
    w_all = pd.to_numeric(
        events_df.get("total_bucket_volume", pd.Series(dtype=float)),
        errors="coerce",
    ).to_numpy(dtype=float)
    xs = list(horizons)
    means: list[float] = []
    ses: list[float] = []

    for h in xs:
        col = f"vw_ret_fwd_{h}"
        vals = pd.to_numeric(
            events_df.get(col, pd.Series(dtype=float)), errors="coerce"
        ).to_numpy(dtype=float)
        mask = np.isfinite(vals) & np.isfinite(w_all) & (w_all > 0)
        if not mask.any():
            means.append(np.nan)
            ses.append(np.nan)
            continue

        v = vals[mask]
        w = w_all[mask]
        wsum = float(np.sum(w))
        mu = float(np.average(v, weights=w))
        means.append(mu)

        if v.size == 1 or wsum <= 0:
            ses.append(0.0)
        else:
            # Weighted SE via Kish effective sample size.
            # This keeps large-volume events appropriately influential while
            # providing uncertainty bands comparable across horizons.
            var_w = float(np.average((v - mu) ** 2, weights=w))
            w2sum = float(np.sum(w**2))
            n_eff = (wsum**2) / w2sum if w2sum > 0 else 0.0
            if n_eff <= 1:
                ses.append(0.0)
            else:
                ses.append(float(np.sqrt(var_w / n_eff)))

    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    arr_means = np.asarray(means, dtype=float)
    arr_ses = np.asarray(ses, dtype=float)
    ok = np.isfinite(arr_means)

    ax.set_xticks(xs)
    ax.set_xlabel("Forward buckets (h)")
    ax.set_ylabel("Event VW return (volume-weighted mean +/- 1 SE)")
    ax.set_title(
        f"{trade_category}: Event-level volume-weighted forward returns with error bars"
    )
    ax.axhline(0.0, color="gray", linewidth=0.9, linestyle="--")

    if ok.any():
        ax.errorbar(
            np.asarray(xs, dtype=float)[ok],
            arr_means[ok],
            yerr=arr_ses[ok],
            fmt="o-",
            color="C0",
            ecolor="C1",
            elinewidth=1.2,
            capsize=3,
            markersize=4.5,
        )
    else:
        ax.text(
            0.5,
            0.5,
            "No finite event-level returns for error bars.",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=10,
        )

    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_category_forward_violin(
    trade_category: str,
    events_df: pd.DataFrame,
    horizons: tuple[int, ...] = FWD_HORIZONS,
) -> plt.Figure:
    by_h = _event_horizon_arrays(events_df, horizons)
    xs = list(horizons)
    data = [by_h[h] for h in xs]
    non_empty = [arr for arr in data if arr.size > 0]

    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    ax.set_xticks(xs)
    ax.set_xlabel("Forward buckets (h)")
    ax.set_ylabel("Event VW return distribution")
    ax.set_title(f"{trade_category}: Event-level return distribution (10 violins)")
    ax.axhline(0.0, color="gray", linewidth=0.9, linestyle="--")

    if non_empty:
        vparts = ax.violinplot(
            data,
            positions=xs,
            widths=0.8,
            showmeans=True,
            showextrema=False,
            showmedians=False,
        )
        for body in vparts["bodies"]:
            body.set_facecolor("C0")
            body.set_edgecolor("black")
            body.set_alpha(0.55)
        if "cmeans" in vparts:
            vparts["cmeans"].set_color("C3")
            vparts["cmeans"].set_linewidth(1.2)
    else:
        ax.text(
            0.5,
            0.5,
            "No finite event-level returns for violin plot.",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=10,
        )

    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def run_category(
    trade_category: str,
    category_dir: Path,
    out_dir: Path,
    *,
    progress: bool = True,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_category_trades(
        category_dir, progress=progress, label=trade_category
    )
    if df.empty:
        print(f"  No parquet rows — writing empty outputs to {out_dir}")
        vpin_df = pd.DataFrame(columns=_VPIN_OUT_COLUMNS)
        vpin_df = add_forward_bucket_returns(vpin_df)
        vw_fwd_table = all_events_vw_fwd_table(vpin_df)
    else:
        if progress:
            print(f"  Loaded {len(df):,} trade rows")
        vpin_df = vpin_by_equal_volume_buckets(
            df,
            n_buckets=N_BUCKETS,
            progress=progress,
            label=trade_category,
        )
        if progress:
            print(f"  VPIN buckets: {len(vpin_df):,} rows — forward returns…")
        vpin_df = add_forward_bucket_returns(vpin_df)
        vw_fwd_table = all_events_vw_fwd_table(vpin_df)

    vpin_path = out_dir / "vpin_df.csv"
    vw_path = out_dir / "vw_fwd_table.csv"
    png_path = out_dir / "category_forward_returns.png"
    err_png_path = out_dir / "category_forward_returns_errorbar.png"
    violin_png_path = out_dir / "category_forward_returns_violin.png"

    if progress:
        print(f"  Saving CSV + PNG…")
    vpin_df.to_csv(vpin_path, index=False)
    vw_fwd_table.to_csv(vw_path, index=False)

    cat_vw = category_vw_from_events_table(vw_fwd_table)
    fig = plot_category_forward_returns(trade_category, cat_vw)
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig_err = plot_category_forward_error_bars(trade_category, vw_fwd_table)
    fig_err.savefig(err_png_path, dpi=150, bbox_inches="tight")
    plt.close(fig_err)

    fig_violin = plot_category_forward_violin(trade_category, vw_fwd_table)
    fig_violin.savefig(violin_png_path, dpi=150, bbox_inches="tight")
    plt.close(fig_violin)

    print(
        "  Wrote "
        f"{vpin_path.name}, {vw_path.name}, {png_path.name}, "
        f"{err_png_path.name}, {violin_png_path.name}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="VPIN + forward returns for every category under data/trades."
    )
    parser.add_argument(
        "--trades-root",
        type=Path,
        default=None,
        help="Root folder containing category subfolders (default: <script>/data/trades)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Base output directory (default: <script>/outputs/vpin_by_category)",
    )
    parser.add_argument(
        "--categories",
        nargs="*",
        default=None,
        help="If set, only run these category folder names (e.g. economics financials).",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable tqdm bars and step prints (for logs/CI).",
    )
    args = parser.parse_args()

    if _check_parquet_engine():
        return 1

    # Resolve paths relative to the project root (parent of this scripts/ directory)
    project_root = Path(__file__).resolve().parent.parent
    trades_root = args.trades_root or (project_root / "data" / "trades")
    output_base = args.output_dir or (project_root / "output" / "vpin_by_category")

    if not trades_root.is_dir():
        print(f"Trades root not found: {trades_root}", file=sys.stderr)
        return 1

    categories = sorted(
        p for p in trades_root.iterdir() if p.is_dir() and not p.name.startswith(".")
    )
    if args.categories:
        wanted = set(args.categories)
        categories = [p for p in categories if p.name in wanted]
        missing = wanted - {p.name for p in categories}
        for m in sorted(missing):
            print(f"Warning: category not found under trades root: {m}", file=sys.stderr)

    if not categories:
        print(f"No category folders under {trades_root}", file=sys.stderr)
        return 1

    show_progress = not args.no_progress

    print(f"Trades root: {trades_root}")
    print(f"Output base: {output_base}")
    print(f"Categories: {[p.name for p in categories]}")
    if show_progress and not _HAVE_TQDM:
        print(
            "(Install tqdm for progress bars: conda install tqdm  or  pip install tqdm)",
            file=sys.stderr,
        )

    cat_iter = tqdm(
        categories,
        desc="Categories",
        unit="cat",
        disable=not show_progress,
    )
    for cat_dir in cat_iter:
        name = cat_dir.name
        if hasattr(cat_iter, "set_postfix_str"):
            cat_iter.set_postfix_str(name, refresh=False)
        print(f"\n=== {name} ===")
        out_dir = output_base / name
        try:
            run_category(name, cat_dir, out_dir, progress=show_progress)
        except Exception as e:
            print(f"  FAILED: {e}", file=sys.stderr)
            traceback.print_exc()
            continue

    print("\nDone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
