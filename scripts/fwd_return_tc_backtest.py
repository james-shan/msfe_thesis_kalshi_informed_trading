#!/usr/bin/env python3
"""
Forward bucket returns with transaction cost and next-bucket entry.

Run from the project root (Thesis/):
  python scripts/fwd_return_tc_backtest.py \\
    --vpin-csv output/vpin_by_category/sports/vpin_df.csv

  python scripts/fwd_return_tc_backtest.py \\
    --base-dir output/vpin_by_category

For each VPIN bucket row b:
  - signed_imbalance > 0  -> long YES
  - signed_imbalance < 0  -> long NO
  - signed_imbalance == 0 -> NaN returns

Entry price is next bucket VWAP (bucket b+1) on the chosen side.
Exit for horizon h in {0..9} is bucket (b+1+h) VWAP on the same side.

Net return formula with dynamic transaction cost:
  c(P) = 0.0175 * P * (1 - P)
  ret = ((exit_price - entry_price) - c(P)) / entry_price
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from tqdm.auto import tqdm

    _HAVE_TQDM = True
except ImportError:
    _HAVE_TQDM = False

    def tqdm(iterable=None, **kwargs):  # type: ignore[misc]
        return iterable if iterable is not None else range(0)


def _log(msg: str, *, via_tqdm_write: bool) -> None:
    if via_tqdm_write and _HAVE_TQDM:
        tqdm.write(msg)
    else:
        print(msg)


FWD_HORIZONS = tuple(range(0, 10))


def _event_horizon_arrays(
    events_df: pd.DataFrame, horizons: tuple[int, ...] = FWD_HORIZONS
) -> dict[int, np.ndarray]:
    out: dict[int, np.ndarray] = {}
    for h in horizons:
        col = f"vw_ret_tc_fwd_{h}"
        if col not in events_df.columns:
            out[h] = np.array([], dtype=float)
            continue
        vals = pd.to_numeric(events_df[col], errors="coerce").to_numpy(dtype=float)
        out[h] = vals[np.isfinite(vals)]
    return out


def plot_forward_error_bars(
    plot_label: str,
    events_df: pd.DataFrame,
    horizons: tuple[int, ...] = FWD_HORIZONS,
) -> plt.Figure:
    w_all = pd.to_numeric(
        events_df.get("total_bucket_volume", pd.Series(dtype=float)),
        errors="coerce",
    ).to_numpy(dtype=float)

    xs = list(horizons)
    means: list[float] = []
    ses: list[float] = []
    for h in xs:
        col = f"vw_ret_tc_fwd_{h}"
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
            var_w = float(np.average((v - mu) ** 2, weights=w))
            w2sum = float(np.sum(w**2))
            n_eff = (wsum**2) / w2sum if w2sum > 0 else 0.0
            ses.append(float(np.sqrt(var_w / n_eff)) if n_eff > 1 else 0.0)

    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    arr_means = np.asarray(means, dtype=float)
    arr_ses = np.asarray(ses, dtype=float)
    ok = np.isfinite(arr_means)

    ax.set_xticks(xs)
    ax.set_xlabel("Forward buckets from next-bucket entry (h)")
    ax.set_ylabel("Event VW net return (mean +/- 1 SE)")
    ax.set_title(f"{plot_label}: Next-bucket entry - VW net return +/- SE")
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


def plot_forward_violin(
    plot_label: str,
    events_df: pd.DataFrame,
    horizons: tuple[int, ...] = FWD_HORIZONS,
) -> plt.Figure:
    by_h = _event_horizon_arrays(events_df, horizons)
    xs = list(horizons)
    data = [by_h[h] for h in xs]
    non_empty = [arr for arr in data if arr.size > 0]

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.set_xticks(xs)
    ax.set_xlabel("Forward buckets from next-bucket entry (h)")
    ax.set_ylabel("Event VW net return distribution")
    ax.set_title(f"{plot_label}: Next-bucket entry - VW net return distribution")
    ax.axhline(0.0, color="gray", linewidth=0.9, linestyle="--")

    if non_empty:
        vparts = ax.violinplot(
            data,
            positions=xs,
            widths=0.72,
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


def save_forward_plots(
    events_df: pd.DataFrame,
    plot_dir: Path,
    plot_label: str,
    *,
    dpi: int = 150,
) -> tuple[Path, Path]:
    plot_dir.mkdir(parents=True, exist_ok=True)
    err_path = plot_dir / "next_bucket_fwd_return_tc_errorbar.png"
    viol_path = plot_dir / "next_bucket_fwd_return_tc_violin.png"
    fig_e = plot_forward_error_bars(plot_label, events_df)
    fig_e.savefig(err_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig_e)
    fig_v = plot_forward_violin(plot_label, events_df)
    fig_v.savefig(viol_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig_v)
    return err_path, viol_path


def all_events_vw_ret_tc_table(
    vpin: pd.DataFrame,
    horizons: tuple[int, ...] = FWD_HORIZONS,
    *,
    progress: bool = True,
    verbose: bool = True,
    via_tqdm_write: bool = False,
) -> pd.DataFrame:
    cols = ["event_ticker", "total_bucket_volume"] + [f"vw_ret_tc_fwd_{h}" for h in horizons]
    if vpin.empty:
        return pd.DataFrame(columns=cols)

    rows: list[dict] = []
    g = vpin.groupby("event_ticker", sort=False)
    n_ev = g.ngroups
    if verbose:
        _log(
            f"  Aggregating {n_ev:,} events (volume-weighted ret_tc_fwd_0..9) ...",
            via_tqdm_write=via_tqdm_write,
        )

    ev_iter = g
    if progress and _HAVE_TQDM:
        ev_iter = tqdm(g, total=n_ev, desc="  Event VW", unit="evt", leave=False)
    for ev, sub in ev_iter:
        vol_sum = float(sub["bucket_volume"].sum())
        row: dict = {"event_ticker": ev, "total_bucket_volume": vol_sum}
        w_all = sub["bucket_volume"].to_numpy(dtype=float)
        for h in horizons:
            col = f"ret_tc_fwd_{h}"
            r = sub[col].to_numpy(dtype=float)
            mask = np.isfinite(r) & np.isfinite(w_all) & (w_all > 0)
            row[f"vw_ret_tc_fwd_{h}"] = (
                float(np.average(r[mask], weights=w_all[mask])) if mask.any() else np.nan
            )
        rows.append(row)

    out_df = pd.DataFrame(rows)
    if verbose:
        _log(
            f"  Aggregation done: {len(out_df):,} event rows x {len(horizons)} horizons.",
            via_tqdm_write=via_tqdm_write,
        )
    return out_df


def add_next_bucket_forward_returns_tc(
    vpin: pd.DataFrame,
    horizons: tuple[int, ...] = FWD_HORIZONS,
) -> pd.DataFrame:
    required = {
        "event_ticker",
        "market_ticker",
        "bucket_id",
        "bucket_yes_vwap",
        "bucket_no_vwap",
        "signed_imbalance",
        "bucket_volume",
    }
    missing = required - set(vpin.columns)
    if missing:
        raise ValueError(f"vpin_df missing columns: {sorted(missing)}")

    if vpin.empty:
        out = vpin.copy()
        out["entry_px_next_bucket"] = np.nan
        out["transaction_cost_from_entry"] = np.nan
        for h in horizons:
            out[f"ret_tc_fwd_{h}"] = np.nan
            out[f"exit_yes_vwap_fwd_{h}"] = np.nan
            out[f"exit_no_vwap_fwd_{h}"] = np.nan
            out[f"exit_px_fwd_{h}"] = np.nan
        return out

    out = vpin.sort_values(
        ["event_ticker", "market_ticker", "bucket_id"]
    ).reset_index(drop=True)
    g = out.groupby(["event_ticker", "market_ticker"], sort=False)

    long_mask = out["signed_imbalance"] > 0
    no_mask = out["signed_imbalance"] < 0
    long_arr = long_mask.to_numpy()
    no_arr = no_mask.to_numpy()

    yes_next = g["bucket_yes_vwap"].shift(-1)
    no_next = g["bucket_no_vwap"].shift(-1)

    entry_px = np.full(len(out), np.nan, dtype=float)
    entry_px[long_arr] = yes_next[long_mask].to_numpy(
        dtype=float, na_value=np.nan
    )
    entry_px[no_arr] = no_next[no_mask].to_numpy(
        dtype=float, na_value=np.nan
    )
    out["entry_px_next_bucket"] = entry_px

    tc_from_entry = np.full(len(out), np.nan, dtype=float)
    valid_entry = np.isfinite(entry_px)
    tc_from_entry[valid_entry] = 0.0175 * entry_px[valid_entry] * (1.0 - entry_px[valid_entry])
    out["transaction_cost_from_entry"] = tc_from_entry

    for h in horizons:
        k = h + 1
        exit_yes = g["bucket_yes_vwap"].shift(-k)
        exit_no = g["bucket_no_vwap"].shift(-k)
        x_yes = exit_yes.to_numpy(dtype=float)
        x_no = exit_no.to_numpy(dtype=float)

        ret = np.full(len(out), np.nan, dtype=float)
        valid_yes = long_arr & np.isfinite(entry_px) & np.isfinite(x_yes) & (entry_px != 0)
        ret[valid_yes] = ((x_yes[valid_yes] - entry_px[valid_yes]) - tc_from_entry[valid_yes]) / entry_px[
            valid_yes
        ]
        valid_no = no_arr & np.isfinite(entry_px) & np.isfinite(x_no) & (entry_px != 0)
        ret[valid_no] = ((x_no[valid_no] - entry_px[valid_no]) - tc_from_entry[valid_no]) / entry_px[
            valid_no
        ]

        out[f"ret_tc_fwd_{h}"] = ret
        out[f"exit_yes_vwap_fwd_{h}"] = exit_yes
        out[f"exit_no_vwap_fwd_{h}"] = exit_no
        out[f"exit_px_fwd_{h}"] = np.where(long_arr, x_yes, x_no)

    return out


def process_one_vpin_csv(
    vpin_path: Path,
    out_vpin_path: Path | None,
    out_vw_path: Path | None,
    *,
    write_bucket_csv: bool,
    aggregate_events: bool,
    write_vw_csv: bool,
    write_plots: bool = True,
    plot_label: str | None = None,
    progress: bool = True,
    verbose: bool = True,
    via_tqdm_write: bool = False,
) -> None:
    use_bar = progress and _HAVE_TQDM
    if verbose:
        _log(f"  Loading CSV: {vpin_path}", via_tqdm_write=via_tqdm_write)
    vpin = pd.read_csv(vpin_path)
    if verbose:
        n_ev = int(vpin["event_ticker"].nunique()) if "event_ticker" in vpin.columns else 0
        n_mkt = (
            int(vpin.groupby(["event_ticker", "market_ticker"], sort=False).ngroups)
            if {"event_ticker", "market_ticker"} <= set(vpin.columns)
            else 0
        )
        _log(
            f"  Loaded {len(vpin):,} bucket rows, {n_ev:,} events, {n_mkt:,} event-market groups.",
            via_tqdm_write=via_tqdm_write,
        )
        _log(
            "  Computing next-bucket net returns with cost 0.0175 * P * (1 - P) ...",
            via_tqdm_write=via_tqdm_write,
        )

    vpin_ext = add_next_bucket_forward_returns_tc(vpin)

    if out_vpin_path is None:
        out_vpin_path = vpin_path.with_name(vpin_path.stem + "_next_bucket_return_tc_fwd.csv")

    if write_bucket_csv:
        out_vpin_path.parent.mkdir(parents=True, exist_ok=True)
        if verbose:
            _log(f"  Writing bucket-level CSV: {out_vpin_path} ...", via_tqdm_write=via_tqdm_write)
        vpin_ext.to_csv(out_vpin_path, index=False)
        if verbose:
            _log(
                f"  Wrote {out_vpin_path} ({len(vpin_ext):,} rows)",
                via_tqdm_write=use_bar and via_tqdm_write,
            )
        else:
            print(f"Wrote {out_vpin_path} ({len(vpin_ext):,} rows)")

    if aggregate_events:
        vw = all_events_vw_ret_tc_table(
            vpin_ext,
            progress=use_bar,
            verbose=verbose,
            via_tqdm_write=via_tqdm_write,
        )
        vw_out = out_vw_path or out_vpin_path.with_name("vw_fwd_table_next_bucket_return_tc.csv")
        if write_vw_csv:
            if verbose:
                _log(f"  Writing event-level CSV: {vw_out} ...", via_tqdm_write=via_tqdm_write)
            vw.to_csv(vw_out, index=False)
            if verbose:
                _log(
                    f"  Wrote {vw_out} ({len(vw):,} events)",
                    via_tqdm_write=use_bar and via_tqdm_write,
                )
            else:
                print(f"Wrote {vw_out} ({len(vw):,} events)")
        if write_plots:
            label = plot_label if plot_label is not None else out_vpin_path.parent.name
            plot_dir = out_vpin_path.parent
            if verbose:
                _log(f"  Saving plots under {plot_dir} ...", via_tqdm_write=via_tqdm_write)
            err_p, viol_p = save_forward_plots(vw, plot_dir, label)
            if verbose:
                _log(
                    f"  Wrote {err_p.name}, {viol_p.name}",
                    via_tqdm_write=use_bar and via_tqdm_write,
                )
            else:
                print(f"Wrote {err_p}, {viol_p}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Add forward net returns (horizons 0-9) with next-bucket VWAP entry "
            "and cost 0.0175 * P * (1 - P)."
        )
    )
    parser.add_argument("--vpin-csv", type=Path, default=None, help="Single vpin_df.csv to process.")
    parser.add_argument("--output-csv", type=Path, default=None, help="Bucket-level output CSV path.")
    parser.add_argument("--output-vw-csv", type=Path, default=None, help="Event-level output CSV path.")
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=None,
        help="Process each <subdir>/vpin_df.csv under this folder.",
    )
    parser.add_argument("--write-bucket-csv", action="store_true", help="Write bucket-level output CSV.")
    parser.add_argument("--write-vw-csv", action="store_true", help="Write event-level VW table CSV.")
    parser.add_argument("--no-vw-table", action="store_true", help="Skip event-level aggregation.")
    parser.add_argument("--no-plots", action="store_true", help="Do not write PNG plots.")
    parser.add_argument("--plot-label", type=str, default=None, help="Figure title prefix.")
    parser.add_argument("--no-progress", action="store_true", help="Disable tqdm/progress logs.")
    args = parser.parse_args()

    write_plots = not args.no_plots
    write_bucket_csv = bool(args.write_bucket_csv)
    write_vw_csv = bool(args.write_vw_csv)
    show_progress = not args.no_progress
    aggregate_events = (not args.no_vw_table) and (write_plots or write_vw_csv)

    if args.base_dir:
        base = args.base_dir.resolve()
        if not base.is_dir():
            print(f"Not a directory: {base}", file=sys.stderr)
            return 1
        subdirs = sorted(p for p in base.iterdir() if p.is_dir() and not p.name.startswith("."))
        work: list[tuple[Path, Path]] = []
        for d in subdirs:
            vp = d / "vpin_df.csv"
            if vp.is_file():
                work.append((d, vp))
            else:
                print(f"  Skip {d.name}: no vpin_df.csv", file=sys.stderr)
        if not work:
            print("No vpin_df.csv found in any subdirectory.", file=sys.stderr)
            return 1

        if show_progress:
            print(f"Processing {len(work)} categories under {base} ...")
        cat_iter = tqdm(
            work,
            desc="Categories",
            unit="cat",
            disable=not (show_progress and _HAVE_TQDM),
        )
        for i, (d, vp) in enumerate(cat_iter, start=1):
            if hasattr(cat_iter, "set_postfix_str"):
                cat_iter.set_postfix_str(d.name, refresh=False)
            if show_progress:
                hdr = f"[{i}/{len(work)}] {d.name}"
                if _HAVE_TQDM:
                    tqdm.write(f"\n{hdr}")
                else:
                    print(f"\n{hdr}")
            process_one_vpin_csv(
                vp,
                out_vpin_path=d / "vpin_df_next_bucket_return_tc_fwd.csv",
                out_vw_path=d / "vw_fwd_table_next_bucket_return_tc.csv",
                write_bucket_csv=write_bucket_csv,
                aggregate_events=aggregate_events,
                write_vw_csv=write_vw_csv,
                write_plots=write_plots,
                plot_label=args.plot_label or d.name,
                progress=show_progress,
                verbose=show_progress,
                via_tqdm_write=bool(show_progress and _HAVE_TQDM),
            )
        print("Done.")
        return 0

    if not args.vpin_csv:
        print("Provide --vpin-csv or --base-dir.", file=sys.stderr)
        return 1

    vpin_path = args.vpin_csv.resolve()
    if not vpin_path.is_file():
        print(f"File not found: {vpin_path}", file=sys.stderr)
        return 1

    out_csv = args.output_csv.resolve() if args.output_csv else None
    out_vw = args.output_vw_csv.resolve() if args.output_vw_csv else None
    default_label = args.plot_label if args.plot_label else vpin_path.parent.name
    process_one_vpin_csv(
        vpin_path,
        out_vpin_path=out_csv,
        out_vw_path=out_vw,
        write_bucket_csv=write_bucket_csv,
        aggregate_events=aggregate_events,
        write_vw_csv=write_vw_csv,
        write_plots=write_plots,
        plot_label=default_label,
        progress=show_progress,
        verbose=show_progress,
        via_tqdm_write=False,
    )
    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
