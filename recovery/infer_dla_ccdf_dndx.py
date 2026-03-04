#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _load_config(summary_json: Path | None) -> dict:
    if summary_json is None or (not summary_json.exists()):
        return {}
    with summary_json.open("r", encoding="utf-8") as file_handle:
        data = json.load(file_handle)
    return data.get("config", {}) if isinstance(data, dict) else {}


def _load_precision_recall_scale(synthetic_eval_summary_json: Path | None) -> tuple[float, float, float]:
    if synthetic_eval_summary_json is None or (not synthetic_eval_summary_json.exists()):
        return float("nan"), float("nan"), 1.0
    with synthetic_eval_summary_json.open("r", encoding="utf-8") as file_handle:
        data = json.load(file_handle)
    cls = data.get("classification_on_true_dla_only", {}) if isinstance(data, dict) else {}
    precision = float(cls.get("precision", np.nan))
    recall = float(cls.get("recall", np.nan))
    if (not np.isfinite(precision)) or (not np.isfinite(recall)) or recall <= 0:
        return precision, recall, 1.0
    return precision, recall, float(precision / recall)


def _dxdz(z: jnp.ndarray, omega_m: float, omega_lambda: float) -> jnp.ndarray:
    ez = jnp.sqrt(float(omega_m) * jnp.power(1.0 + z, 3.0) + float(omega_lambda))
    return jnp.power(1.0 + z, 2.0) / ez


def _delta_x_one(z0: float, z1: float, *, omega_m: float, omega_lambda: float, n_grid: int = 256) -> float:
    if (not np.isfinite(z0)) or (not np.isfinite(z1)) or (z1 <= z0):
        return 0.0
    z = jnp.linspace(float(z0), float(z1), int(n_grid), dtype=jnp.float32)
    integrand = _dxdz(z, omega_m=float(omega_m), omega_lambda=float(omega_lambda))
    return float(jnp.trapezoid(integrand, z))


def _parse_z_bins(spec: str) -> list[tuple[float, float, str]]:
    text = str(spec).strip()
    if text == "":
        return []
    chunks = [c.strip() for c in text.split(",") if c.strip()]
    out: list[tuple[float, float, str]] = []
    for chunk in chunks:
        clean = chunk.replace("–", "-").replace("—", "-").replace("−", "-").replace(" ", "")
        parts = clean.split("-")
        if len(parts) != 2:
            raise ValueError(f"Invalid z-bin format: '{chunk}'")
        lo = float(parts[0])
        hi = float(parts[1])
        if hi <= lo:
            raise ValueError(f"Non-increasing z-bin: '{chunk}'")
        out.append((lo, hi, f"{lo:.2f}-{hi:.2f}"))
    return out


def _compute_sightline_z_bounds(
    *,
    z_src: jnp.ndarray,
    valid_lam_min: jnp.ndarray,
    valid_lam_max: jnp.ndarray,
    forest_rest_min_aa: float,
    forest_rest_max_aa: float,
    fit_edge_buffer_aa: float,
    lya_peak_buffer_aa: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lya = 1215.67
    lya_center_max = float(lya - float(lya_peak_buffer_aa))
    n_spec = int(z_src.shape[0])
    z_lo = np.full((n_spec,), np.nan, dtype=np.float32)
    z_hi = np.full((n_spec,), np.nan, dtype=np.float32)
    valid = np.zeros((n_spec,), dtype=bool)
    for i in range(n_spec):
        z_s = float(z_src[i])
        lo = max(float(forest_rest_min_aa), float(valid_lam_min[i]) + float(fit_edge_buffer_aa))
        hi = min(
            float(forest_rest_max_aa),
            float(valid_lam_max[i]) - float(fit_edge_buffer_aa),
            float(lya_center_max),
        )
        if (not np.isfinite(lo)) or (not np.isfinite(hi)) or (hi <= lo):
            continue
        z0 = (lo * (1.0 + z_s) / lya) - 1.0
        z1 = (hi * (1.0 + z_s) / lya) - 1.0
        if (not np.isfinite(z0)) or (not np.isfinite(z1)) or (z1 <= z0):
            continue
        z_lo[i] = float(z0)
        z_hi[i] = float(z1)
        valid[i] = True
    return z_lo, z_hi, valid


def _sum_delta_x_intersections(
    *,
    z_lo: np.ndarray,
    z_hi: np.ndarray,
    valid: np.ndarray,
    omega_m: float,
    omega_lambda: float,
    z_bin: tuple[float, float] | None = None,
) -> tuple[float, int]:
    total = 0.0
    n_valid = 0
    for i in range(int(z_lo.shape[0])):
        if not bool(valid[i]):
            continue
        a = float(z_lo[i])
        b = float(z_hi[i])
        if z_bin is not None:
            a = max(a, float(z_bin[0]))
            b = min(b, float(z_bin[1]))
        if (not np.isfinite(a)) or (not np.isfinite(b)) or (b <= a):
            continue
        dx_i = _delta_x_one(a, b, omega_m=omega_m, omega_lambda=omega_lambda)
        if dx_i <= 0:
            continue
        total += dx_i
        n_valid += 1
    return float(total), int(n_valid)


def _ccdf_counts(values: jnp.ndarray, weights: jnp.ndarray, grid: jnp.ndarray) -> jnp.ndarray:
    if int(values.shape[0]) == 0:
        return jnp.zeros_like(grid, dtype=jnp.float32)
    out = []
    for g in np.asarray(grid):
        out.append(jnp.sum(jnp.where(values >= float(g), weights, 0.0)))
    return jnp.asarray(out, dtype=jnp.float32)


def main() -> int:
    parser = argparse.ArgumentParser(description="Infer DLA CCDF and dN/dX from LATIS classifier outputs.")
    parser.add_argument("--inference-npz", type=Path, required=True)
    parser.add_argument(
        "--latis-summary-json",
        type=Path,
        default=None,
        help="`latis_classifier_summary.json` from apply_window_classifier_latis.py (used to infer config defaults).",
    )
    parser.add_argument(
        "--synthetic-eval-summary-json",
        type=Path,
        default=None,
        help="Optional synthetic eval summary used for global purity/completeness correction.",
    )
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=-1.0, help="If <0, use threshold stored in inference npz.")
    parser.add_argument("--min-lognhi", type=float, default=20.3)
    parser.add_argument("--max-lognhi", type=float, default=22.2)
    parser.add_argument("--n-grid", type=int, default=120)
    parser.add_argument("--forest-rest-min-aa", type=float, default=-1.0)
    parser.add_argument("--forest-rest-max-aa", type=float, default=-1.0)
    parser.add_argument("--fit-edge-buffer-aa", type=float, default=-1.0)
    parser.add_argument("--lya-peak-buffer-aa", type=float, default=-1.0)
    parser.add_argument(
        "--z-bins",
        type=str,
        default="2.0-2.17,2.17-2.33,2.33-2.50,2.5-2.67,2.67-2.83,2.83-3.0",
        help="Comma-separated absorber redshift bins (format: z0-z1). Bins may overlap.",
    )
    parser.add_argument("--omega-m", type=float, default=0.31)
    parser.add_argument("--omega-lambda", type=float, default=0.69)
    parser.add_argument(
        "--weight-mode",
        type=str,
        choices=["binary", "probability"],
        default="binary",
        help="`binary` counts each selected DLA as 1; `probability` uses classifier probability as weight.",
    )
    args = parser.parse_args()

    if not args.inference_npz.exists():
        raise FileNotFoundError(f"Missing inference file: {args.inference_npz}")
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    cfg = _load_config(args.latis_summary_json)
    forest_rest_min_aa = float(args.forest_rest_min_aa if args.forest_rest_min_aa >= 0 else cfg.get("forest_rest_min_aa", 1040.0))
    forest_rest_max_aa = float(args.forest_rest_max_aa if args.forest_rest_max_aa >= 0 else cfg.get("forest_rest_max_aa", 1200.0))
    fit_edge_buffer_aa = float(args.fit_edge_buffer_aa if args.fit_edge_buffer_aa >= 0 else cfg.get("fit_edge_buffer_aa", 10.0))
    lya_peak_buffer_aa = float(args.lya_peak_buffer_aa if args.lya_peak_buffer_aa >= 0 else cfg.get("lya_peak_buffer_aa", 0.0))

    inf = np.load(args.inference_npz, allow_pickle=True)
    prob = jnp.asarray(inf["probability"], dtype=jnp.float32)
    pred_pos = jnp.asarray(inf["predicted_positive"], dtype=jnp.int8) > 0
    lognhi = jnp.asarray(inf["predicted_lognhi"], dtype=jnp.float32)
    z_src = jnp.asarray(inf["z_src"], dtype=jnp.float32)
    valid = jnp.asarray(inf["valid_for_inference"], dtype=jnp.int8) > 0
    valid_lam_min = jnp.asarray(inf["valid_lam_min"], dtype=jnp.float32)
    valid_lam_max = jnp.asarray(inf["valid_lam_max"], dtype=jnp.float32)
    thr_npz = float(np.asarray(inf["threshold"]).reshape(-1)[0]) if "threshold" in inf.files else 0.5
    threshold = float(thr_npz if args.threshold < 0 else args.threshold)

    if bool("predicted_z_abs" in inf.files):
        z_abs = jnp.asarray(inf["predicted_z_abs"], dtype=jnp.float32)
    else:
        z_abs = jnp.full_like(lognhi, jnp.nan)

    select = valid & jnp.isfinite(prob) & jnp.isfinite(lognhi) & (lognhi >= float(args.min_lognhi)) & (prob >= float(threshold))
    if int(jnp.sum(pred_pos)) > 0:
        select = select & pred_pos
    values = lognhi[select]
    probs_sel = prob[select]
    weights = jnp.ones_like(values) if str(args.weight_mode) == "binary" else jnp.clip(probs_sel, 0.0, 1.0)
    n_eff = float(jnp.sum(weights))

    z_bins = _parse_z_bins(str(args.z_bins))
    z_lo, z_hi, path_valid = _compute_sightline_z_bounds(
        z_src=z_src,
        valid_lam_min=valid_lam_min,
        valid_lam_max=valid_lam_max,
        forest_rest_min_aa=forest_rest_min_aa,
        forest_rest_max_aa=forest_rest_max_aa,
        fit_edge_buffer_aa=fit_edge_buffer_aa,
        lya_peak_buffer_aa=lya_peak_buffer_aa,
    )
    delta_x_total, n_path_spec = _sum_delta_x_intersections(
        z_lo=z_lo,
        z_hi=z_hi,
        valid=path_valid,
        omega_m=float(args.omega_m),
        omega_lambda=float(args.omega_lambda),
    )
    dndx_raw = float(n_eff / delta_x_total) if delta_x_total > 0 else float("nan")
    dndx_raw_err = float(np.sqrt(max(n_eff, 0.0)) / delta_x_total) if delta_x_total > 0 else float("nan")

    precision, recall, scale = _load_precision_recall_scale(args.synthetic_eval_summary_json)
    dndx_corr = float(dndx_raw * scale) if np.isfinite(dndx_raw) else float("nan")
    dndx_corr_err = float(dndx_raw_err * scale) if np.isfinite(dndx_raw_err) else float("nan")

    grid = jnp.linspace(float(args.min_lognhi), float(args.max_lognhi), int(args.n_grid), dtype=jnp.float32)
    counts_ge = _ccdf_counts(values, weights, grid)
    counts0 = float(counts_ge[0]) if counts_ge.shape[0] > 0 else 0.0
    ccdf_fraction = jnp.asarray(counts_ge / max(counts0, 1e-8), dtype=jnp.float32)
    cum_dndx_raw = jnp.asarray(counts_ge / max(delta_x_total, 1e-8), dtype=jnp.float32)
    cum_dndx_corr = jnp.asarray(cum_dndx_raw * float(scale), dtype=jnp.float32)

    out_csv = outdir / "inferred_dla_ccdf_dndx.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as file_handle:
        writer = csv.DictWriter(
            file_handle,
            fieldnames=["lognhi_threshold", "ccdf_fraction", "cum_dndx_raw", "cum_dndx_corrected"],
        )
        writer.writeheader()
        for i in range(int(grid.shape[0])):
            writer.writerow(
                {
                    "lognhi_threshold": float(grid[i]),
                    "ccdf_fraction": float(ccdf_fraction[i]),
                    "cum_dndx_raw": float(cum_dndx_raw[i]),
                    "cum_dndx_corrected": float(cum_dndx_corr[i]),
                }
            )

    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(8.2, 9.0), sharex=True)
    x = np.asarray(grid, dtype=np.float32)
    y_ccdf = np.asarray(ccdf_fraction, dtype=np.float32)
    y_raw = np.asarray(cum_dndx_raw, dtype=np.float32)
    y_corr = np.asarray(cum_dndx_corr, dtype=np.float32)

    ax0.plot(x, y_ccdf, color="#377eb8", lw=1.6, label="Inferred CCDF (fraction)")
    ax0.set_yscale("log")
    ax0.set_ylim(1e-4, 1.05)
    ax0.set_ylabel(r"$P(\log N_{\mathrm{HI}} \geq x)$")
    ax0.grid(True, alpha=0.2, which="both")
    ax0.legend(frameon=False)

    ax1.plot(x, y_raw, color="#e41a1c", lw=1.6, label=r"Cumulative $(dN/dX)_{\geq x}$ raw")
    if np.isfinite(scale) and (abs(scale - 1.0) > 1e-6):
        ax1.plot(x, y_corr, color="#4daf4a", lw=1.4, ls="--", label=r"Cumulative $(dN/dX)_{\geq x}$ corrected")
    ax1.set_yscale("log")
    ax1.set_xlabel(r"$\log_{10} N_{\mathrm{HI}}$")
    ax1.set_ylabel(r"$(dN/dX)_{\geq x}$")
    ax1.grid(True, alpha=0.2, which="both")
    ax1.legend(frameon=False)
    fig.tight_layout()
    out_plot = outdir / "inferred_dla_ccdf_dndx.png"
    fig.savefig(out_plot, dpi=220)
    plt.close(fig)

    z_abs_np = np.asarray(z_abs, dtype=np.float32)
    select_np = np.asarray(select, dtype=bool)
    lognhi_np = np.asarray(lognhi, dtype=np.float32)
    prob_np = np.asarray(prob, dtype=np.float32)
    last_bin_index = max(len(z_bins) - 1, 0)
    by_bin_summary: list[dict] = []
    by_bin_rows: list[dict] = []
    out_plot_bins = None
    out_csv_bins = None
    if len(z_bins) > 0:
        figb, (axb0, axb1) = plt.subplots(2, 1, figsize=(9.0, 10.0), sharex=True)
        colors = plt.cm.tab10(np.linspace(0.0, 1.0, max(len(z_bins), 1)))
        for ib, (z0, z1, label) in enumerate(z_bins):
            in_bin = select_np & np.isfinite(z_abs_np) & (z_abs_np >= float(z0))
            if ib == last_bin_index:
                in_bin = in_bin & (z_abs_np <= float(z1))
            else:
                in_bin = in_bin & (z_abs_np < float(z1))
            vals_bin = jnp.asarray(lognhi_np[in_bin], dtype=jnp.float32)
            probs_bin = jnp.asarray(prob_np[in_bin], dtype=jnp.float32)
            w_bin = jnp.ones_like(vals_bin) if str(args.weight_mode) == "binary" else jnp.clip(probs_bin, 0.0, 1.0)
            n_eff_bin = float(jnp.sum(w_bin))
            delta_x_bin, n_path_bin = _sum_delta_x_intersections(
                z_lo=z_lo,
                z_hi=z_hi,
                valid=path_valid,
                z_bin=(float(z0), float(z1)),
                omega_m=float(args.omega_m),
                omega_lambda=float(args.omega_lambda),
            )
            dndx_raw_bin = float(n_eff_bin / delta_x_bin) if delta_x_bin > 0 else float("nan")
            dndx_raw_err_bin = float(np.sqrt(max(n_eff_bin, 0.0)) / delta_x_bin) if delta_x_bin > 0 else float("nan")
            dndx_corr_bin = float(dndx_raw_bin * scale) if np.isfinite(dndx_raw_bin) else float("nan")
            dndx_corr_err_bin = float(dndx_raw_err_bin * scale) if np.isfinite(dndx_raw_err_bin) else float("nan")

            counts_ge_bin = _ccdf_counts(vals_bin, w_bin, grid)
            counts0_bin = float(counts_ge_bin[0]) if counts_ge_bin.shape[0] > 0 else 0.0
            ccdf_bin = jnp.asarray(counts_ge_bin / max(counts0_bin, 1e-8), dtype=jnp.float32)
            cum_raw_bin = jnp.asarray(counts_ge_bin / max(delta_x_bin, 1e-8), dtype=jnp.float32)
            cum_corr_bin = jnp.asarray(cum_raw_bin * float(scale), dtype=jnp.float32)

            c = colors[ib]
            axb0.plot(np.asarray(grid), np.asarray(ccdf_bin), lw=1.5, color=c, label=f"{label} (N={int(np.sum(in_bin))})")
            axb1.plot(np.asarray(grid), np.asarray(cum_raw_bin), lw=1.5, color=c, label=f"{label} raw")
            if np.isfinite(scale) and (abs(scale - 1.0) > 1e-6):
                axb1.plot(np.asarray(grid), np.asarray(cum_corr_bin), lw=1.2, ls="--", color=c, alpha=0.9, label=f"{label} corr")

            for i in range(int(grid.shape[0])):
                by_bin_rows.append(
                    {
                        "z_bin_label": str(label),
                        "z_bin_min": float(z0),
                        "z_bin_max": float(z1),
                        "lognhi_threshold": float(grid[i]),
                        "ccdf_fraction": float(ccdf_bin[i]),
                        "cum_dndx_raw": float(cum_raw_bin[i]),
                        "cum_dndx_corrected": float(cum_corr_bin[i]),
                        "n_selected_unweighted": int(np.sum(in_bin)),
                        "n_effective_weighted": float(n_eff_bin),
                        "delta_x_bin": float(delta_x_bin),
                    }
                )

            by_bin_summary.append(
                {
                    "z_bin_label": str(label),
                    "z_bin_min": float(z0),
                    "z_bin_max": float(z1),
                    "n_selected_unweighted": int(np.sum(in_bin)),
                    "n_effective_weighted": float(n_eff_bin),
                    "n_sightlines_with_path_overlap": int(n_path_bin),
                    "delta_x_bin": float(delta_x_bin),
                    "dndx_raw": float(dndx_raw_bin),
                    "dndx_raw_poisson_err": float(dndx_raw_err_bin),
                    "dndx_corrected": float(dndx_corr_bin),
                    "dndx_corrected_poisson_err": float(dndx_corr_err_bin),
                }
            )

        axb0.set_yscale("log")
        axb0.set_ylim(1e-4, 1.05)
        axb0.set_ylabel(r"$P(\log N_{\mathrm{HI}} \geq x)$")
        axb0.grid(True, alpha=0.2, which="both")
        axb0.legend(frameon=False, fontsize=8, ncol=2)

        axb1.set_yscale("log")
        axb1.set_xlabel(r"$\log_{10} N_{\mathrm{HI}}$")
        axb1.set_ylabel(r"$(dN/dX)_{\geq x}$")
        axb1.grid(True, alpha=0.2, which="both")
        axb1.legend(frameon=False, fontsize=7, ncol=2)
        figb.tight_layout()
        out_plot_bins = outdir / "inferred_dla_ccdf_dndx_by_zbin.png"
        figb.savefig(out_plot_bins, dpi=220)
        plt.close(figb)

        out_csv_bins = outdir / "inferred_dla_ccdf_dndx_by_zbin.csv"
        with out_csv_bins.open("w", newline="", encoding="utf-8") as file_handle:
            writer = csv.DictWriter(
                file_handle,
                fieldnames=[
                    "z_bin_label",
                    "z_bin_min",
                    "z_bin_max",
                    "lognhi_threshold",
                    "ccdf_fraction",
                    "cum_dndx_raw",
                    "cum_dndx_corrected",
                    "n_selected_unweighted",
                    "n_effective_weighted",
                    "delta_x_bin",
                ],
            )
            writer.writeheader()
            for row in by_bin_rows:
                writer.writerow(row)

    sel_z = np.asarray(z_abs[select], dtype=np.float32)
    z_range = [float(np.nanmin(sel_z)), float(np.nanmax(sel_z))] if sel_z.size > 0 and np.any(np.isfinite(sel_z)) else [float("nan"), float("nan")]
    summary = {
        "selection": {
            "threshold": float(threshold),
            "weight_mode": str(args.weight_mode),
            "min_lognhi": float(args.min_lognhi),
            "n_selected": int(np.asarray(values).shape[0]),
            "n_effective_weighted": float(n_eff),
            "z_abs_range_selected": z_range,
            "z_bins_spec": str(args.z_bins),
        },
        "survey_path": {
            "delta_x_total": float(delta_x_total),
            "n_sightlines_with_path": int(n_path_spec),
            "forest_rest_min_aa": float(forest_rest_min_aa),
            "forest_rest_max_aa": float(forest_rest_max_aa),
            "fit_edge_buffer_aa": float(fit_edge_buffer_aa),
            "lya_peak_buffer_aa": float(lya_peak_buffer_aa),
            "omega_m": float(args.omega_m),
            "omega_lambda": float(args.omega_lambda),
        },
        "dndx": {
            "raw": float(dndx_raw),
            "raw_poisson_err": float(dndx_raw_err),
            "corrected": float(dndx_corr),
            "corrected_poisson_err": float(dndx_corr_err),
            "precision_used": float(precision),
            "recall_used": float(recall),
            "scale_precision_over_recall": float(scale),
        },
        "outputs": {
            "ccdf_dndx_csv": str(out_csv),
            "ccdf_dndx_png": str(out_plot),
            "ccdf_dndx_by_zbin_csv": str(out_csv_bins) if out_csv_bins is not None else None,
            "ccdf_dndx_by_zbin_png": str(out_plot_bins) if out_plot_bins is not None else None,
        },
        "redshift_bins": by_bin_summary,
    }
    out_summary = outdir / "inferred_dla_ccdf_dndx_summary.json"
    out_summary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"Wrote: {out_csv}")
    print(f"Wrote: {out_plot}")
    if out_csv_bins is not None:
        print(f"Wrote: {out_csv_bins}")
    if out_plot_bins is not None:
        print(f"Wrote: {out_plot_bins}")
    print(f"Wrote: {out_summary}")
    print(f"dN/dX raw = {dndx_raw:.4g} ± {dndx_raw_err:.3g}")
    if np.isfinite(precision) and np.isfinite(recall):
        print(f"dN/dX corrected = {dndx_corr:.4g} ± {dndx_corr_err:.3g} (scale={scale:.3f}; precision={precision:.3f}, recall={recall:.3f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
