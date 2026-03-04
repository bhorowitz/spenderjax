#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import wofz

# Ensure repo-root imports work when executed as `python recovery/evaluate_synthetic_classifier.py`.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from recovery.train_window_classifier import WindowCnn


def _weighted_smooth(x: np.ndarray, valid: np.ndarray, k: int) -> np.ndarray:
    if k <= 1:
        return x.astype(np.float32, copy=False)
    kernel = np.ones(int(k), dtype=np.float32)
    xv = np.where(valid, x, 0.0).astype(np.float32, copy=False)
    w = valid.astype(np.float32, copy=False)
    num = np.convolve(xv, kernel, mode="same")
    den = np.convolve(w, kernel, mode="same")
    out = np.full_like(xv, np.nan, dtype=np.float32)
    good = den > 0
    out[good] = num[good] / den[good]
    return out


def _safe_log10_err(err: np.ndarray) -> np.ndarray:
    out = np.full_like(err, np.nan, dtype=np.float32)
    ok = np.isfinite(err) & (err > 0)
    out[ok] = np.log10(err[ok]).astype(np.float32)
    return out


def _voigt_transmission_grid(
    lambda_rest_aa: np.ndarray,
    centers_rest_aa: np.ndarray,
    log_nhi: np.ndarray,
    *,
    b_kms: float,
    chunk_size: int = 512,
) -> np.ndarray:
    if centers_rest_aa.size == 0:
        return np.ones((0, lambda_rest_aa.size), dtype=np.float32)

    lya_aa = 1215.67
    f_lya = 0.4164
    gamma_lya = 6.265e8
    c_kms = 2.99792458e5

    lambda0_cm = lya_aa * 1e-8
    b_cms = float(b_kms) * 1e5
    a_param = (gamma_lya * lambda0_cm) / (4.0 * np.pi * b_cms)
    coeff = 1.497e-15 * (f_lya * lya_aa / float(b_kms))

    lam = np.asarray(lambda_rest_aa, dtype=np.float64)[None, :]
    centers = np.asarray(centers_rest_aa, dtype=np.float64)
    nhi = np.power(10.0, np.asarray(log_nhi, dtype=np.float64))

    out = np.ones((centers.size, lambda_rest_aa.size), dtype=np.float32)
    for i0 in range(0, centers.size, int(chunk_size)):
        sl = slice(i0, min(centers.size, i0 + int(chunk_size)))
        cen = centers[sl][:, None]
        u = (c_kms / float(b_kms)) * ((lam / cen) - 1.0)
        h = np.real(wofz(u + 1j * a_param)) / np.sqrt(np.pi)
        tau = coeff * nhi[sl][:, None] * h
        out[sl] = np.exp(-tau).astype(np.float32)
    return out


def _pick_threshold(summary: dict, requested: float) -> float:
    if requested >= 0:
        return float(requested)
    table = summary.get("precision_recall_table", [])
    if not table:
        return 0.5
    # High-purity operating point: best recall with precision >= 0.9.
    candidates = [row for row in table if float(row.get("precision", 0.0)) >= 0.9]
    if not candidates:
        return 0.5
    best = max(candidates, key=lambda row: float(row.get("recall", 0.0)))
    return float(best["threshold"])


def _ccdf(x: np.ndarray, grid: np.ndarray) -> np.ndarray:
    if x.size == 0:
        return np.zeros_like(grid, dtype=np.float32)
    out = np.zeros_like(grid, dtype=np.float32)
    for i, g in enumerate(grid):
        out[i] = float(np.mean(x >= float(g)))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate trained synthetic-window classifier at spectrum level and produce "
            "misclassification examples + true vs inferred CCDF plots."
        )
    )
    parser.add_argument("--injections-npz", type=Path, default=Path("recovery/plots/synthetic_dla_injections.npz"))
    parser.add_argument(
        "--model-params-npy",
        type=Path,
        default=Path("recovery/plots/window_classifier_e12_tuned/window_classifier_params.npy"),
    )
    parser.add_argument(
        "--model-summary-json",
        type=Path,
        default=Path("recovery/plots/window_classifier_e12_tuned/window_classifier_summary.json"),
    )
    parser.add_argument("--outdir", type=Path, default=Path("recovery/plots/window_classifier_e12_tuned"))
    parser.add_argument("--window-size", type=int, default=257)
    parser.add_argument("--forest-rest-min-aa", type=float, default=1040.0)
    parser.add_argument("--forest-rest-max-aa", type=float, default=1200.0)
    parser.add_argument("--threshold", type=float, default=-1.0, help="If <0, pick high-purity threshold from summary table.")
    parser.add_argument("--b-kms", type=float, default=30.0)
    parser.add_argument("--min-valid-frac", type=float, default=0.8)
    parser.add_argument(
        "--fit-edge-buffer-aa",
        type=float,
        default=10.0,
        help=(
            "Exclude fit centers within this rest-frame buffer from each spectrum's valid "
            "data-range edges."
        ),
    )
    parser.add_argument("--batch-size", type=int, default=1024)
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    if not args.injections_npz.exists():
        raise FileNotFoundError(f"Missing injections file: {args.injections_npz}")
    if not args.model_params_npy.exists():
        raise FileNotFoundError(f"Missing model params file: {args.model_params_npy}")
    if not args.model_summary_json.exists():
        raise FileNotFoundError(f"Missing model summary file: {args.model_summary_json}")

    inj = np.load(args.injections_npz, allow_pickle=True)
    lam = np.asarray(inj["lambda_rest_aa"], dtype=np.float32)
    flux_noisy = np.asarray(inj["flux_noisy"], dtype=np.float32)
    flux_true = np.asarray(inj["flux_true"], dtype=np.float32)
    cont = np.asarray(inj["continuum"], dtype=np.float32)
    err = np.asarray(inj["err"], dtype=np.float32)
    weight = np.asarray(inj["weight"], dtype=np.float32)
    has_dla = np.asarray(inj["has_dla"], dtype=np.int8) > 0
    is_lls = np.asarray(inj["is_lls"], dtype=np.int8) > 0
    lognhi_true = np.asarray(inj["log_nhi"], dtype=np.float32)
    center_true = np.asarray(inj["center_rest_aa"], dtype=np.float32)

    n_spec, n_lam = flux_noisy.shape
    half = int(args.window_size) // 2
    if int(args.window_size) % 2 != 1:
        raise ValueError("--window-size must be odd.")

    with args.model_summary_json.open("r", encoding="utf-8") as file_handle:
        model_summary = json.load(file_handle)
    threshold = _pick_threshold(model_summary, float(args.threshold))

    ckpt = np.load(args.model_params_npy, allow_pickle=True).item()
    params = ckpt["params"]
    target_scaling = ckpt.get("target_scaling", {})
    off_mean = float(target_scaling.get("offset_mean", 0.0))
    off_std = float(target_scaling.get("offset_std", 1.0))
    nhi_mean = float(target_scaling.get("lognhi_mean", 0.0))
    nhi_std = float(target_scaling.get("lognhi_std", 1.0))
    off_std = off_std if off_std > 0 else 1.0
    nhi_std = nhi_std if nhi_std > 0 else 1.0

    valid = np.isfinite(flux_noisy) & np.isfinite(err) & np.isfinite(cont) & (err > 0) & (np.abs(cont) > 0) & (weight > 0)
    valid_lam_min = np.full((n_spec,), np.nan, dtype=np.float32)
    valid_lam_max = np.full((n_spec,), np.nan, dtype=np.float32)
    for i in range(n_spec):
        ok = valid[i]
        if not np.any(ok):
            continue
        lam_i = lam[ok]
        valid_lam_min[i] = np.nanmin(lam_i)
        valid_lam_max[i] = np.nanmax(lam_i)

    t = np.full_like(flux_noisy, np.nan, dtype=np.float32)
    sigma_t = np.full_like(err, np.nan, dtype=np.float32)
    t[valid] = (flux_noisy[valid] / cont[valid]).astype(np.float32)
    sigma_t[valid] = (err[valid] / np.abs(cont[valid])).astype(np.float32)
    t = np.where(np.isfinite(t), np.clip(t, -0.5, 2.0), np.nan).astype(np.float32)
    t_sm3 = np.full_like(t, np.nan, dtype=np.float32)
    t_sm7 = np.full_like(t, np.nan, dtype=np.float32)
    t_sm15 = np.full_like(t, np.nan, dtype=np.float32)
    for i in range(n_spec):
        t_sm3[i] = _weighted_smooth(t[i], valid[i], 3)
        t_sm7[i] = _weighted_smooth(t[i], valid[i], 7)
        t_sm15[i] = _weighted_smooth(t[i], valid[i], 15)
    logerr = _safe_log10_err(err)

    forest = (lam >= float(args.forest_rest_min_aa)) & (lam <= float(args.forest_rest_max_aa))
    forest_idx = np.where(forest)[0]
    forest_idx = forest_idx[(forest_idx >= half) & (forest_idx < (n_lam - half))]

    centers_seed = np.full((n_spec,), -1, dtype=np.int32)
    x_win = np.zeros((n_spec, int(args.window_size), 8), dtype=np.float32)
    valid_spec = np.zeros((n_spec,), dtype=bool)

    for i in range(n_spec):
        cand = forest_idx.copy()
        lo = float(valid_lam_min[i]) + float(args.fit_edge_buffer_aa) if np.isfinite(valid_lam_min[i]) else np.inf
        hi = float(valid_lam_max[i]) - float(args.fit_edge_buffer_aa) if np.isfinite(valid_lam_max[i]) else -np.inf
        cand = cand[(lam[cand] >= lo) & (lam[cand] <= hi)]
        if cand.size == 0:
            continue
        # Choose center at minimum smoothed transmission in forest as "best-fit DLA seed".
        t7 = t_sm7[i, cand]
        good = np.isfinite(t7)
        if not np.any(good):
            continue
        ci = int(cand[np.nanargmin(t7)])
        lo = ci - half
        hi = ci + half + 1
        vw = valid[i, lo:hi]
        if float(np.mean(vw.astype(np.float32))) < float(args.min_valid_frac):
            continue

        feat = np.zeros((int(args.window_size), 8), dtype=np.float32)
        feat[:, 0] = np.nan_to_num(flux_noisy[i, lo:hi], nan=0.0, posinf=0.0, neginf=0.0)
        feat[:, 1] = np.nan_to_num(logerr[i, lo:hi], nan=0.0, posinf=0.0, neginf=0.0)
        feat[:, 2] = np.nan_to_num(t[i, lo:hi], nan=0.0, posinf=0.0, neginf=0.0)
        feat[:, 3] = np.nan_to_num(sigma_t[i, lo:hi], nan=0.0, posinf=0.0, neginf=0.0)
        feat[:, 4] = vw.astype(np.float32)
        feat[:, 5] = np.nan_to_num(t_sm3[i, lo:hi], nan=0.0, posinf=0.0, neginf=0.0)
        feat[:, 6] = np.nan_to_num(t_sm7[i, lo:hi], nan=0.0, posinf=0.0, neginf=0.0)
        feat[:, 7] = np.nan_to_num(t_sm15[i, lo:hi], nan=0.0, posinf=0.0, neginf=0.0)

        centers_seed[i] = ci
        x_win[i] = feat
        valid_spec[i] = True

    model = WindowCnn()

    @jax.jit
    def _forward(batch: jnp.ndarray):
        cls_logit, off_scaled, nhi_scaled = model.apply({"params": params}, batch)
        prob = jax.nn.sigmoid(cls_logit)
        return prob, off_scaled, nhi_scaled

    prob = np.full((n_spec,), np.nan, dtype=np.float32)
    off_pred = np.full((n_spec,), np.nan, dtype=np.float32)
    nhi_pred = np.full((n_spec,), np.nan, dtype=np.float32)
    idx_valid = np.where(valid_spec)[0]
    for i0 in range(0, len(idx_valid), int(args.batch_size)):
        sl = idx_valid[i0 : i0 + int(args.batch_size)]
        batch = jnp.asarray(x_win[sl], dtype=jnp.float32)
        p, o_s, n_s = _forward(batch)
        prob[sl] = np.asarray(p, dtype=np.float32)
        off_pred[sl] = np.asarray(o_s, dtype=np.float32) * off_std + off_mean
        nhi_pred[sl] = np.asarray(n_s, dtype=np.float32) * nhi_std + nhi_mean

    center_pred_idx = centers_seed.astype(np.float32) + np.nan_to_num(off_pred, nan=0.0).astype(np.float32)
    center_pred_idx = np.clip(center_pred_idx, 0.0, float(n_lam - 1))
    center_pred = np.interp(center_pred_idx, np.arange(n_lam, dtype=np.float32), lam).astype(np.float32)
    nhi_pred = np.clip(nhi_pred, 18.0, 23.0)
    pred_in_range = (
        np.isfinite(center_pred)
        & np.isfinite(valid_lam_min)
        & np.isfinite(valid_lam_max)
        & (center_pred >= (valid_lam_min + float(args.fit_edge_buffer_aa)))
        & (center_pred <= (valid_lam_max - float(args.fit_edge_buffer_aa)))
    )

    trans_pred = np.ones_like(flux_true, dtype=np.float32)
    pred_fit = valid_spec & pred_in_range & np.isfinite(nhi_pred)
    if np.any(pred_fit):
        t_pred = _voigt_transmission_grid(
            lambda_rest_aa=lam,
            centers_rest_aa=center_pred[pred_fit],
            log_nhi=nhi_pred[pred_fit],
            b_kms=float(args.b_kms),
        )
        trans_pred[pred_fit] = t_pred
    flux_predfit = (cont * trans_pred).astype(np.float32)

    pred_pos = valid_spec & pred_in_range & np.isfinite(prob) & (prob >= float(threshold))
    true_dla = has_dla & (~is_lls) & np.isfinite(lognhi_true) & (lognhi_true >= 20.3)

    # Build misclassification severity for true DLA examples.
    mis_score = np.full((n_spec,), np.nan, dtype=np.float32)
    true_idx_est = np.full((n_spec,), np.nan, dtype=np.float32)
    finite_center = np.isfinite(center_true)
    true_idx_est[finite_center] = np.interp(center_true[finite_center], lam, np.arange(n_lam, dtype=np.float32))
    for i in np.where(true_dla & valid_spec)[0].tolist():
        if not pred_pos[i]:
            mis_score[i] = 100.0 + float(threshold - np.nan_to_num(prob[i], nan=0.0))
            continue
        nhi_err = abs(float(nhi_pred[i] - lognhi_true[i]))
        cen_err = abs(float(center_pred_idx[i] - true_idx_est[i])) if np.isfinite(true_idx_est[i]) else 0.0
        mis_score[i] = nhi_err + 0.02 * cen_err

    bins = [(20.3, 20.7), (20.7, 21.1), (21.1, 21.5), (21.5, 22.2)]
    worst_by_bin: list[int] = []
    for lo, hi in bins:
        sel = np.where(true_dla & valid_spec & (lognhi_true >= lo) & (lognhi_true < hi) & np.isfinite(mis_score))[0]
        if sel.size == 0:
            worst_by_bin.append(-1)
            continue
        worst_by_bin.append(int(sel[np.nanargmax(mis_score[sel])]))

    # Plot 1: worst misclassification example in each true-NHI bin.
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.0), sharex=True, sharey=True)
    axes = axes.ravel()
    x0, x1 = 1005.0, 1245.0
    xmask = (lam >= x0) & (lam <= x1)
    for ax, idx, (lo, hi) in zip(axes, worst_by_bin, bins):
        if idx < 0:
            ax.text(0.5, 0.5, f"No sample in bin [{lo},{hi})", ha="center", va="center")
            ax.set_axis_off()
            continue
        ax.plot(lam[xmask], flux_noisy[idx, xmask], color="0.25", lw=0.9, label="Mock observed")
        ax.plot(lam[xmask], cont[idx, xmask], color="#377eb8", lw=1.2, label="True continuum")
        ax.plot(lam[xmask], flux_true[idx, xmask], color="#d95f02", lw=1.2, label="Continuum + true DLA")
        ax.plot(lam[xmask], flux_predfit[idx, xmask], color="#e41a1c", lw=1.2, ls="--", label="Best-fit DLA")
        if np.isfinite(center_true[idx]):
            ax.axvline(float(center_true[idx]), color="#984ea3", lw=1.0, alpha=0.6, ls=":")
        if np.isfinite(center_pred[idx]):
            ax.axvline(float(center_pred[idx]), color="#e41a1c", lw=1.0, alpha=0.7, ls="--")
        ttl = (
            f"{lo:.1f}<=logNHI<{hi:.1f} | prob={prob[idx]:.2f} {'TP' if pred_pos[idx] else 'MISS'}\n"
            f"true={lognhi_true[idx]:.2f}, pred={nhi_pred[idx]:.2f}, score={mis_score[idx]:.2f}"
        )
        ax.set_title(ttl, fontsize=9)
        ax.grid(True, alpha=0.2)
        ax.set_ylim(-0.2, 1.6)
    axes[0].legend(loc="upper right", fontsize=8, frameon=False)
    for ax in axes[2:]:
        ax.set_xlabel(r"Rest wavelength [$\AA$]")
    for ax in (axes[0], axes[2]):
        ax.set_ylabel("Normalized flux")
    fig.tight_layout()
    out_examples = outdir / "synthetic_extreme_misclass_examples_by_nhi_bin.png"
    fig.savefig(out_examples, dpi=200)
    plt.close(fig)

    # Plot 2: true vs inferred CCDF (DLA-only).
    ccdf_grid = np.linspace(20.3, 22.2, 120, dtype=np.float32)
    true_vals = lognhi_true[true_dla]
    inferred_vals = nhi_pred[pred_pos & np.isfinite(nhi_pred) & (nhi_pred >= 20.3)]
    true_ccdf = _ccdf(true_vals, ccdf_grid)
    inferred_ccdf = _ccdf(inferred_vals, ccdf_grid)

    fig2, ax2 = plt.subplots(1, 1, figsize=(8.0, 5.2))
    ax2.plot(ccdf_grid, true_ccdf, color="#377eb8", lw=1.6, label=f"True CCDF (N={len(true_vals)})")
    ax2.plot(ccdf_grid, inferred_ccdf, color="#e41a1c", lw=1.6, ls="--", label=f"Inferred CCDF (N={len(inferred_vals)})")
    ax2.set_yscale("log")
    ax2.set_ylim(1e-4, 1.0)
    ax2.set_xlabel(r"$\log_{10} N_{\mathrm{HI}}$")
    ax2.set_ylabel(r"$P(\log N_{\mathrm{HI}} \geq x)$")
    ax2.set_title(f"True vs inferred CCDF (threshold={threshold:.3f})")
    ax2.grid(True, alpha=0.2, which="both")
    ax2.legend(frameon=False)
    fig2.tight_layout()
    out_ccdf = outdir / "synthetic_true_vs_inferred_ccdf.png"
    fig2.savefig(out_ccdf, dpi=200)
    plt.close(fig2)

    # Save per-spectrum inference for reproducibility.
    out_npz = outdir / "synthetic_spectrum_level_inference.npz"
    np.savez_compressed(
        out_npz,
        probability=prob.astype(np.float32),
        predicted_positive=pred_pos.astype(np.int8),
        threshold=np.float32(threshold),
        center_seed_idx=centers_seed.astype(np.int32),
        center_pred_idx=center_pred_idx.astype(np.float32),
        center_pred_rest_aa=center_pred.astype(np.float32),
        predicted_lognhi=nhi_pred.astype(np.float32),
        predicted_offset_pix=off_pred.astype(np.float32),
        true_has_dla=has_dla.astype(np.int8),
        true_is_lls=is_lls.astype(np.int8),
        true_lognhi=lognhi_true.astype(np.float32),
        true_center_rest_aa=center_true.astype(np.float32),
    )

    # Simple scalar diagnostics.
    tp = int(np.sum(pred_pos & true_dla))
    fp = int(np.sum(pred_pos & (~true_dla)))
    fn = int(np.sum((~pred_pos) & true_dla & valid_spec))
    precision = float(tp / max(tp + fp, 1))
    recall = float(tp / max(tp + fn, 1))
    summary = {
        "threshold": float(threshold),
        "fit_edge_buffer_aa": float(args.fit_edge_buffer_aa),
        "n_spectra": int(n_spec),
        "n_valid_for_inference": int(np.sum(valid_spec)),
        "n_true_dla": int(np.sum(true_dla)),
        "n_predicted_positive": int(np.sum(pred_pos)),
        "classification_on_true_dla_only": {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": precision,
            "recall": recall,
        },
        "ccdf_grid_minmax": [float(ccdf_grid[0]), float(ccdf_grid[-1])],
        "outputs": {
            "misclass_examples_png": str(out_examples),
            "ccdf_png": str(out_ccdf),
            "inference_npz": str(out_npz),
        },
    }
    out_summary = outdir / "synthetic_classifier_eval_summary.json"
    out_summary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"Wrote: {out_examples}")
    print(f"Wrote: {out_ccdf}")
    print(f"Wrote: {out_npz}")
    print(f"Wrote: {out_summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
