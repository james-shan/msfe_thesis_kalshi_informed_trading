#!/usr/bin/env python3
"""
Batch regression pipeline: runs clustered OLS models for each trade category
and saves CSVs (and optional coefficient plots) under output/analysis/.

Reads data from the same pipeline as the Jupyter notebooks (src/data_pipeline.py).
The full dependency chain (raw trades → enriched → buckets → features) is built
automatically for any missing intermediate layer.

Run from the project root (Thesis/):
  python scripts/run_regression_inference_by_category.py
  python scripts/run_regression_inference_by_category.py --categories financials companies
  python scripts/run_regression_inference_by_category.py --plots
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import statsmodels.api as sm

SKIP_DIR_NAMES = frozenset(
    {"src", "demo", "Archive", "output", "__pycache__", ".ipynb_checkpoints"}
)


def resolve_thesis_paths(script_path: Path) -> Tuple[Path, Path]:
    d = script_path.resolve().parent
    # Script at project root
    if (d / "Archive" / "src" / "data_pipeline.py").is_file():
        return d, d / "Archive"
    if (d / "src" / "data_pipeline.py").is_file():
        return d.parent, d
    # Script in a subdirectory (e.g. scripts/)
    if (d.parent / "Archive" / "src" / "data_pipeline.py").is_file():
        return d.parent, d.parent / "Archive"
    if (d.parent / "src" / "data_pipeline.py").is_file():
        return d.parent.parent, d.parent
    raise FileNotFoundError(
        "Could not find src/data_pipeline.py. Expected the script to live at "
        "the project root or inside a direct subdirectory (e.g. scripts/)."
    )


def list_trade_categories(data_root: Path) -> List[str]:
    """
    Categories are either flat (data/<cat>/*.parquet) or nested (data/trades/<cat>/*.parquet).
    """
    if not data_root.is_dir():
        raise FileNotFoundError(f"Data root not found: {data_root}")
    names: List[str] = []
    trades_root = data_root / "trades"
    roots = [trades_root] if trades_root.is_dir() else [data_root]
    for root in roots:
        for p in sorted(root.iterdir()):
            if not p.is_dir() or p.name.startswith(".") or p.name in SKIP_DIR_NAMES:
                continue
            try:
                if any(f.suffix == ".parquet" for f in p.iterdir()):
                    names.append(p.name)
            except OSError:
                continue
    if names:
        return sorted(set(names))
    for p in sorted(data_root.iterdir()):
        if not p.is_dir() or p.name.startswith(".") or p.name in SKIP_DIR_NAMES:
            continue
        if p.name == "trades":
            continue
        try:
            if any(f.suffix == ".parquet" for f in p.iterdir()):
                names.append(p.name)
        except OSError:
            continue
    return sorted(set(names))


def prepare_regression_sample(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy().replace([np.inf, -np.inf], np.nan)
    numeric_cols = [
        "signed_imbalance",
        "VPIN",
        "ret_fwd_1",
        "ret_fwd_3",
        "abs_ret_fwd_1",
        "abs_ret_fwd_3",
        "days_to_event",
        "bucket_close_price",
        "bucket_close_price_lag1",
        "VPIN_lag1",
        "signed_imbalance_lag1",
        "VPIN_rollmean_3",
        "signed_imbalance_rollmean_3",
    ]
    for c in numeric_cols:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    if "bucket_close_price" in out.columns:
        out["log_price"] = np.log(out["bucket_close_price"].clip(lower=1e-6))
    return out


def fit_clustered_ols(
    df: pd.DataFrame,
    y_col: str,
    x_cols: List[str],
    cluster_col: str = "market_ticker",
):
    cols = [y_col] + x_cols + [cluster_col]
    work = df[cols].dropna().copy()
    y = work[y_col]
    X = sm.add_constant(work[x_cols], has_constant="add")
    model = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": work[cluster_col]})
    return model, work


def extract_model_table(model, model_name: str, y_col: str) -> pd.DataFrame:
    rows = []
    for param in model.params.index:
        rows.append(
            {
                "model": model_name,
                "y": y_col,
                "term": param,
                "coef": float(model.params[param]),
                "se": float(model.bse[param]),
                "t": float(model.tvalues[param]),
                "p": float(model.pvalues[param]),
                "n_obs": int(model.nobs),
                "r2": float(model.rsquared),
            }
        )
    return pd.DataFrame(rows)


def run_model_grid(
    df: pd.DataFrame, specs: dict, cluster_col: str = "market_ticker"
) -> Tuple[pd.DataFrame, dict]:
    tables = []
    fitted = {}
    for model_name, spec in specs.items():
        need = [spec["y"]] + list(spec["x"]) + [cluster_col]
        missing = [c for c in need if c not in df.columns]
        if missing:
            rolling = sorted(
                c for c in df.columns if "rollmean" in c or "rollstd" in c
            )
            ex = rolling[:6] if rolling else ["(no rolling cols)"]
            raise KeyError(
                f"Model {model_name!r} missing columns {missing}. "
                f"Example rolling cols: {ex}. ..."
            )
        model, work = fit_clustered_ols(
            df, y_col=spec["y"], x_cols=spec["x"], cluster_col=cluster_col
        )
        fitted[model_name] = {"model": model, "work": work}
        tables.append(extract_model_table(model, model_name=model_name, y_col=spec["y"]))
    return pd.concat(tables, ignore_index=True), fitted


def compact_results(df_results: pd.DataFrame) -> pd.DataFrame:
    return (
        df_results[df_results["term"] != "const"]
        .sort_values(["y", "model", "term"])
        .reset_index(drop=True)
    )


def baseline_specs() -> dict:
    return {
        "dir_ret1_uni": {"y": "ret_fwd_1", "x": ["signed_imbalance"]},
        "dir_ret3_uni": {"y": "ret_fwd_3", "x": ["signed_imbalance"]},
        "abs1_vpin_uni": {"y": "abs_ret_fwd_1", "x": ["VPIN"]},
        "abs3_vpin_uni": {"y": "abs_ret_fwd_3", "x": ["VPIN"]},
        "dir_ret1_both": {
            "y": "ret_fwd_1",
            "x": ["signed_imbalance", "VPIN", "VPIN_rollmean_3"],
        },
        "dir_ret3_both": {
            "y": "ret_fwd_3",
            "x": ["signed_imbalance", "VPIN", "VPIN_rollmean_3"],
        },
        "abs1_both": {
            "y": "abs_ret_fwd_1",
            "x": ["signed_imbalance", "VPIN", "VPIN_rollmean_3"],
        },
        "abs3_both": {
            "y": "abs_ret_fwd_3",
            "x": ["signed_imbalance", "VPIN", "VPIN_rollmean_3"],
        },
    }


def controlled_specs() -> dict:
    ctrl = [
        "signed_imbalance",
        "VPIN",
        "bucket_close_price_lag1",
        "signed_imbalance_lag1",
        "VPIN_lag1",
        "signed_imbalance_rollmean_3",
        "VPIN_rollmean_3",
        "days_to_event",
    ]
    return {
        "dir_ret1_ctrl": {"y": "ret_fwd_1", "x": ctrl},
        "dir_ret3_ctrl": {"y": "ret_fwd_3", "x": ctrl},
        "abs1_ctrl": {"y": "abs_ret_fwd_1", "x": ctrl},
        "abs3_ctrl": {"y": "abs_ret_fwd_3", "x": ctrl},
    }


def run_windowed_regressions(
    df: pd.DataFrame, windows_days=(30, 7, 3, 1), cluster_col="market_ticker"
) -> pd.DataFrame:
    rows = []
    specs = {
        "dir_ret1_uni": {"y": "ret_fwd_1", "x": ["signed_imbalance"]},
        "dir_ret3_uni": {"y": "ret_fwd_3", "x": ["signed_imbalance"]},
        "abs1_vpin_uni": {"y": "abs_ret_fwd_1", "x": ["VPIN"]},
        "abs3_vpin_uni": {"y": "abs_ret_fwd_3", "x": ["VPIN"]},
    }
    for d in windows_days:
        sub = df[df["days_to_event"] <= d].copy()
        if len(sub) < 100:
            continue
        res, _ = run_model_grid(sub, specs, cluster_col=cluster_col)
        res = res.copy()
        res["window"] = f"<= {d}d"
        rows.append(res)
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def run_late_volume_regressions(
    df: pd.DataFrame, thresholds=(0.8, 0.9), cluster_col="market_ticker"
) -> pd.DataFrame:
    rows = []
    specs = {
        "dir_ret1_uni": {"y": "ret_fwd_1", "x": ["signed_imbalance"]},
        "dir_ret3_uni": {"y": "ret_fwd_3", "x": ["signed_imbalance"]},
        "abs1_vpin_uni": {"y": "abs_ret_fwd_1", "x": ["VPIN"]},
        "abs3_vpin_uni": {"y": "abs_ret_fwd_3", "x": ["VPIN"]},
    }
    for th in thresholds:
        sub = df[df["bucket_frac"] >= th].copy()
        if len(sub) < 100:
            continue
        res, _ = run_model_grid(sub, specs, cluster_col=cluster_col)
        res = res.copy()
        res["window"] = f">= {th:.1f}"
        rows.append(res)
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def _plot_coef_table(
    df_results: pd.DataFrame, title: str, out_path: Path
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tmp = compact_results(df_results).copy()
    if tmp.empty:
        return
    tmp["label"] = tmp["model"] + " | " + tmp["term"]
    fig, ax = plt.subplots(figsize=(10, max(4, 0.35 * len(tmp))))
    y_pos = np.arange(len(tmp))
    ax.errorbar(tmp["coef"], y_pos, xerr=1.96 * tmp["se"], fmt="o", capsize=3)
    ax.axvline(0, linestyle="--", linewidth=1)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(tmp["label"])
    ax.set_title(title)
    ax.set_xlabel("Coefficient (95% CI)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()


def run_one_category(
    category: str,
    bucket_kind: str,
    data_root: Path,
    analysis_dir: Path,
    rebuild: bool,
    max_files: Optional[int],
    verbose: bool,
    plots: bool,
    get_feature_table,
    enriched_dir: str,
    buckets_dir: str,
    features_dir: str,
) -> None:

    base_path = str(data_root)

    if verbose:
        print(f"\n=== {category} / {bucket_kind} ===", flush=True)

    df = get_feature_table(
        category=category,
        bucket_kind=bucket_kind,
        base_path=base_path,
        enriched_dir=enriched_dir,
        buckets_dir=buckets_dir,
        features_dir=features_dir,
        rebuild=rebuild,
        max_files=max_files,
        verbose=verbose,
    )
    base = prepare_regression_sample(df)
    if verbose:
        print(f"  sample shape: {base.shape}", flush=True)

    bspec = baseline_specs()
    cspec = controlled_specs()

    baseline_results, _ = run_model_grid(base, bspec, cluster_col="market_ticker")
    controlled_results, _ = run_model_grid(base, cspec, cluster_col="market_ticker")
    event_cluster_results, _ = run_model_grid(base, bspec, cluster_col="event_ticker")

    late_time_results = run_windowed_regressions(
        base, windows_days=(30, 7, 3, 1), cluster_col="market_ticker"
    )

    vol_df = base.copy()
    max_bucket = vol_df.groupby("market_ticker")["bucket_id"].transform("max")
    vol_df["bucket_frac"] = np.where(max_bucket > 0, vol_df["bucket_id"] / max_bucket, np.nan)
    late_vol_results = run_late_volume_regressions(
        vol_df, thresholds=(0.8, 0.9), cluster_col="market_ticker"
    )

    combo = vol_df[(vol_df["days_to_event"] <= 7) & (vol_df["bucket_frac"] >= 0.9)].copy()
    combo_results = None
    if len(combo) >= 100:
        combo_specs = {
            "dir_ret1_uni": {"y": "ret_fwd_1", "x": ["signed_imbalance"]},
            "dir_ret3_uni": {"y": "ret_fwd_3", "x": ["signed_imbalance"]},
            "abs1_vpin_uni": {"y": "abs_ret_fwd_1", "x": ["VPIN"]},
            "abs3_vpin_uni": {"y": "abs_ret_fwd_3", "x": ["VPIN"]},
            "dir_ret1_both": {"y": "ret_fwd_1", "x": ["signed_imbalance", "VPIN"]},
            "abs1_both": {"y": "abs_ret_fwd_1", "x": ["signed_imbalance", "VPIN"]},
        }
        combo_results, _ = run_model_grid(combo, combo_specs, cluster_col="market_ticker")

    analysis_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{category}_{bucket_kind}"
    baseline_results.to_csv(analysis_dir / f"{stem}_reg_baseline.csv", index=False)
    controlled_results.to_csv(analysis_dir / f"{stem}_reg_controlled.csv", index=False)
    event_cluster_results.to_csv(analysis_dir / f"{stem}_reg_event_cluster.csv", index=False)
    if not late_time_results.empty:
        late_time_results.to_csv(analysis_dir / f"{stem}_reg_late_time.csv", index=False)
    if not late_vol_results.empty:
        late_vol_results.to_csv(analysis_dir / f"{stem}_reg_late_volume.csv", index=False)
    if combo_results is not None:
        combo_results.to_csv(analysis_dir / f"{stem}_reg_combo_late_vol_event.csv", index=False)

    if verbose:
        print(f"  saved tables under {analysis_dir}", flush=True)

    if plots:
        _plot_coef_table(
            baseline_results,
            f"{category} / {bucket_kind}: baseline clustered OLS",
            analysis_dir / f"{stem}_plot_baseline.png",
        )
        _plot_coef_table(
            controlled_results,
            f"{category} / {bucket_kind}: controlled clustered OLS",
            analysis_dir / f"{stem}_plot_controlled.png",
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--categories",
        nargs="+",
        default=None,
        help="Defaults to all parquet categories under Archive/data/",
    )
    parser.add_argument("--bucket-kind", default="volume")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Parquets + metadata (default: Thesis/Archive/data)",
    )
    parser.add_argument(
        "--analysis-dir",
        type=Path,
        default=None,
        help="Default: Thesis/Archive/output/analysis",
    )
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--max-files", type=int, default=None)
    parser.add_argument("--plots", action="store_true", help="Save PNG coefficient plots")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    script = Path(__file__).resolve()
    thesis, archive_dir = resolve_thesis_paths(script)
    data_root = args.data_root or (archive_dir / "data")
    data_root = data_root.resolve()
    analysis_dir = args.analysis_dir or (archive_dir / "output" / "analysis")
    analysis_dir = analysis_dir.resolve()

    categories = args.categories
    if categories is None:
        categories = list_trade_categories(data_root)
    if not categories:
        raise SystemExit(f"No categories found under {data_root}")

    verbose = not args.quiet

    sys.path.insert(0, str(archive_dir))
    from src.data_pipeline import (  # noqa: E402
        BUCKETS_DIR,
        ENRICHED_DIR,
        FEATURES_DIR,
        get_feature_table,
    )

    # ENRICHED_DIR / BUCKETS_DIR / FEATURES_DIR are relative to the project root,
    # not to data_root (which contains only raw API data).
    enriched_dir = str(archive_dir / ENRICHED_DIR)
    buckets_dir = str(archive_dir / BUCKETS_DIR)
    features_dir = str(archive_dir / FEATURES_DIR)

    for cat in categories:
        run_one_category(
            category=cat,
            bucket_kind=args.bucket_kind,
            data_root=data_root,
            analysis_dir=analysis_dir,
            rebuild=args.rebuild,
            max_files=args.max_files,
            verbose=verbose,
            plots=args.plots,
            get_feature_table=get_feature_table,
            enriched_dir=enriched_dir,
            buckets_dir=buckets_dir,
            features_dir=features_dir,
        )

    if verbose:
        print(f"\nFinished. Outputs in {analysis_dir}")


if __name__ == "__main__":
    main()
