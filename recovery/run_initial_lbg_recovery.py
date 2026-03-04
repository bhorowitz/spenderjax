#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
import sys
import warnings
from dataclasses import asdict
from pathlib import Path

import jax.numpy as jnp
import numpy as np
from astropy.table import Table
from astropy.units import UnitsWarning

# Ensure repo-root imports work when executed as `python recovery/run_initial_lbg_recovery.py`.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent_examples.latis_find_dla_candidates import (
    _as_str_array,
    _filled_float32,
    _plot_hist,
    _plot_one_window,
    _plot_scatter,
    compute_metrics_for_one,
)


def _load_name_list(path: Path) -> set[str]:
    names: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        names.add(stripped)
    return names


def _resolve_qso_path(path: Path) -> Path | None:
    if path.exists():
        return path
    if path.name == "QSO.txt":
        alt = path.with_name("QSO")
        if alt.exists():
            return alt
    return None


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Initial LBG-only DLA recovery analysis: "
            "computes heuristic DLA metrics, applies a high-purity threshold, "
            "and writes diagnostic plots/tables to recovery/plots."
        )
    )
    parser.add_argument("--datadir", type=Path, default=Path("latis_v1.0"))
    parser.add_argument("--outdir", type=Path, default=Path("recovery/plots"))
    parser.add_argument("--qso-exclude-file", type=Path, default=Path("QSO.txt"))
    parser.add_argument("--topn", type=int, default=300, help="Write top-N rows by score to the candidates CSV.")
    parser.add_argument("--plot-n", type=int, default=40, help="Write per-object plots for top-N rows.")
    parser.add_argument("--forest-rest-min-aa", type=float, default=1040.0)
    parser.add_argument("--forest-rest-max-aa", type=float, default=1200.0)
    parser.add_argument("--smooth-aa", type=float, default=3.0)
    parser.add_argument("--deficit-window-aa", type=float, default=20.0)
    parser.add_argument(
        "--score-thresh",
        type=float,
        default=10.0,
        help="High-purity starting threshold (tunable) on best deficit SNR.",
    )
    parser.add_argument(
        "--t-low-thresh",
        type=float,
        default=0.4,
        help="Transmission threshold for contiguous low-T segment definition.",
    )
    parser.add_argument(
        "--min-low-width-aa",
        type=float,
        default=10.0,
        help="Minimum contiguous low-T width for candidate selection.",
    )
    parser.add_argument("--min-forest-pix", type=int, default=60)
    args = parser.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UnitsWarning)
        zspec = Table.read(args.datadir / "latis_zspec.fits")
        spectra = Table.read(args.datadir / "latis_spectra.fits")

    names = _as_str_array(np.asarray(zspec["name"]))
    fields = _as_str_array(np.asarray(zspec["field"]))
    comments = _as_str_array(np.asarray(zspec["comments"]))
    ra = np.asarray(zspec["RA"], dtype=float)
    dec = np.asarray(zspec["Dec"], dtype=float)
    z = np.asarray(zspec["z"], dtype=float)
    zqual = np.asarray(zspec["zqual"])
    rmag = np.asarray(zspec["rmag"], dtype=float)
    tomo = np.asarray(zspec["tomo"], dtype=bool)
    brionly = np.asarray(zspec["brionly"], dtype=bool)
    adc_corr = np.asarray(zspec["adc_corr"], dtype=bool)
    manualz = np.asarray(zspec["manualz"], dtype=bool)

    isqso = np.asarray(zspec["isqso"], dtype=bool)
    isstar = np.asarray(zspec["isstar"], dtype=bool)
    badredux = np.asarray(zspec["badredux"], dtype=bool)

    qso_exclude_path = _resolve_qso_path(Path(args.qso_exclude_file))
    qso_exclude_names: set[str] = set()
    if qso_exclude_path is not None:
        qso_exclude_names = _load_name_list(qso_exclude_path)
    qso_exclude_mask = np.asarray([name in qso_exclude_names for name in names], dtype=bool)

    # LBG-only sample, excluding known/possible AGN listed in QSO.txt.
    lbg_mask = (~isqso) & (~isstar) & (z > 2.0) & (~badredux) & np.isfinite(z) & (~qso_exclude_mask)

    wave_obs = _filled_float32(spectra[0]["wave"])
    flux_all = np.asarray(spectra["flux"].filled(np.nan), dtype=np.float32)
    err_all = np.asarray(spectra["error"].filled(np.nan), dtype=np.float32)
    model_mfr_all = np.asarray(spectra["model_mfr"].filled(np.nan), dtype=np.float32)

    score_all = np.full(len(zspec), np.nan, dtype=np.float32)
    metrics = []

    for i in np.where(lbg_mask)[0].tolist():
        metric = compute_metrics_for_one(
            irow=int(i),
            name=names[i],
            field=fields[i],
            ra_deg=ra[i],
            dec_deg=dec[i],
            z_src=float(z[i]),
            zqual=int(zqual[i]),
            rmag=float(rmag[i]),
            tomo=bool(tomo[i]),
            brionly=bool(brionly[i]),
            adc_corr=bool(adc_corr[i]),
            manualz=bool(manualz[i]),
            comments=comments[i],
            wave_obs_aa=wave_obs,
            flux_obs=flux_all[i],
            err_obs=err_all[i],
            model_mfr=model_mfr_all[i],
            forest_rest_min_aa=float(args.forest_rest_min_aa),
            forest_rest_max_aa=float(args.forest_rest_max_aa),
            smooth_aa=float(args.smooth_aa),
            deficit_window_aa=float(args.deficit_window_aa),
            t_low_thresh=float(args.t_low_thresh),
            min_low_width_aa=float(args.min_low_width_aa),
            min_forest_pix=int(args.min_forest_pix),
        )
        if metric is None:
            continue
        metrics.append(metric)
        score_all[i] = float(metric.best_deficit_snr)

    metrics.sort(key=lambda row: (np.nan_to_num(row.best_deficit_snr, nan=-np.inf)), reverse=True)
    topn = int(min(max(args.topn, 0), len(metrics)))
    rows = metrics[:topn]
    candidates = [
        row
        for row in metrics
        if (row.best_deficit_snr >= float(args.score_thresh))
        and (row.longest_low_width_aa >= float(args.min_low_width_aa))
    ]

    out_metrics_csv = args.outdir / "lbg_recovery_metrics.csv"
    out_candidates_csv = args.outdir / "lbg_recovery_candidates.csv"
    out_summary_json = args.outdir / "lbg_recovery_summary.json"
    out_hist_png = args.outdir / "lbg_recovery_score_hist.png"
    out_scatter_png = args.outdir / "lbg_recovery_score_vs_z.png"
    out_plot_dir = args.outdir / "lbg_recovery_top_plots"
    out_plot_dir.mkdir(parents=True, exist_ok=True)

    with out_metrics_csv.open("w", newline="", encoding="utf-8") as file_handle:
        writer = csv.DictWriter(file_handle, fieldnames=list(asdict(metrics[0]).keys()) if metrics else ["irow"])
        writer.writeheader()
        for row in metrics:
            writer.writerow(asdict(row))

    with out_candidates_csv.open("w", newline="", encoding="utf-8") as file_handle:
        writer = csv.DictWriter(file_handle, fieldnames=list(asdict(rows[0]).keys()) if rows else ["irow"])
        writer.writeheader()
        for row in candidates[:topn]:
            writer.writerow(asdict(row))

    finite_lbg_scores = np.isfinite(score_all) & lbg_mask
    if np.any(finite_lbg_scores):
        _plot_hist(out_hist_png, score_all[finite_lbg_scores], thresh=float(args.score_thresh))
        _plot_scatter(out_scatter_png, z[finite_lbg_scores], score_all[finite_lbg_scores], thresh=float(args.score_thresh))

    nplot = int(min(max(args.plot_n, 0), len(rows)))
    for row in rows[:nplot]:
        out_path = out_plot_dir / f"dla_{row.name}_z{row.z_src:.4f}_score{row.best_deficit_snr:.1f}.png"
        _plot_one_window(
            out_path,
            name=row.name,
            z_src=row.z_src,
            wave_obs_aa=wave_obs,
            flux_obs=flux_all[row.irow],
            err_obs=err_all[row.irow],
            model_mfr=model_mfr_all[row.irow],
            rest_min=float(args.forest_rest_min_aa),
            rest_max=1218.0,
            t_low_thresh=float(args.t_low_thresh),
        )

    summary = {
        "sample": {
            "selection": "LBG_main = (~isqso) & (~isstar) & (z>2.0) & (~badredux) & finite(z)",
            "qso_exclude_file": str(qso_exclude_path) if qso_exclude_path is not None else None,
            "qso_exclude_loaded": int(len(qso_exclude_names)),
            "qso_exclude_matched": int(jnp.sum(jnp.asarray(qso_exclude_mask, dtype=jnp.int32))),
            "n_total": int(len(zspec)),
            "n_lbg_after_all_filters": int(jnp.sum(jnp.asarray(lbg_mask, dtype=jnp.int32))),
        },
        "thresholds": {
            "score_thresh": float(args.score_thresh),
            "t_low_thresh": float(args.t_low_thresh),
            "min_low_width_aa": float(args.min_low_width_aa),
            "min_forest_pix": int(args.min_forest_pix),
            "forest_rest_min_aa": float(args.forest_rest_min_aa),
            "forest_rest_max_aa": float(args.forest_rest_max_aa),
            "smooth_aa": float(args.smooth_aa),
            "deficit_window_aa": float(args.deficit_window_aa),
            "topn": int(topn),
            "plot_n": int(nplot),
        },
        "results": {
            "n_with_metrics": int(len(metrics)),
            "n_candidates": int(len(candidates)),
            "score_percentiles_lbg": {
                "p50": float(jnp.nanpercentile(jnp.asarray(score_all[finite_lbg_scores]), 50.0)) if np.any(finite_lbg_scores) else float("nan"),
                "p90": float(jnp.nanpercentile(jnp.asarray(score_all[finite_lbg_scores]), 90.0)) if np.any(finite_lbg_scores) else float("nan"),
                "p99": float(jnp.nanpercentile(jnp.asarray(score_all[finite_lbg_scores]), 99.0)) if np.any(finite_lbg_scores) else float("nan"),
            },
        },
        "outputs": {
            "metrics_csv": str(out_metrics_csv),
            "candidates_csv": str(out_candidates_csv),
            "hist_png": str(out_hist_png),
            "scatter_png": str(out_scatter_png),
            "top_plots_dir": str(out_plot_dir),
        },
    }
    out_summary_json.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"Wrote: {out_metrics_csv}")
    print(f"Wrote: {out_candidates_csv}")
    print(f"Wrote: {out_summary_json}")
    if np.any(finite_lbg_scores):
        print(f"Wrote: {out_hist_png}")
        print(f"Wrote: {out_scatter_png}")
    print(f"Wrote: {out_plot_dir} (top {nplot} plots)")
    if candidates:
        best = candidates[0]
        print(
            f"Top candidate: {best.name} z_src={best.z_src:.4f} "
            f"score={best.best_deficit_snr:.1f} z_abs_est={best.z_abs_est:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
