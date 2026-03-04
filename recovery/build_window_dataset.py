#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _weighted_smooth(x: np.ndarray, valid: np.ndarray, k: int) -> np.ndarray:
    if k <= 1:
        return x.astype(np.float32, copy=False)
    kernel = np.ones(int(k), dtype=np.float32)
    xv = np.where(valid, x, 0.0).astype(np.float32, copy=False)
    w = valid.astype(np.float32, copy=False)
    num = np.convolve(xv, kernel, mode="same")
    den = np.convolve(w, kernel, mode="same")
    out = np.full_like(xv, np.nan, dtype=np.float32)
    ok = den > 0
    out[ok] = num[ok] / den[ok]
    return out


def _closest_index(wave: np.ndarray, x: float) -> int:
    return int(np.argmin(np.abs(wave - float(x))))


def _safe_log10_err(err: np.ndarray) -> np.ndarray:
    out = np.full_like(err, np.nan, dtype=np.float32)
    ok = np.isfinite(err) & (err > 0)
    out[ok] = np.log10(err[ok]).astype(np.float32)
    return out


def _plot_label_hist(path: Path, y_cls: np.ndarray, y_lognhi: np.ndarray, y_offset: np.ndarray) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    axes[0].hist(y_cls.astype(np.float32), bins=np.array([-0.5, 0.5, 1.5]), color="#377eb8", alpha=0.85, rwidth=0.9)
    axes[0].set_xticks([0, 1])
    axes[0].set_xlabel("Class label")
    axes[0].set_ylabel("Count")
    axes[0].set_title("Class balance")
    axes[0].grid(True, alpha=0.2)

    pos = y_cls > 0
    axes[1].hist(y_lognhi[pos], bins=40, color="#d95f02", alpha=0.85, edgecolor="none")
    axes[1].set_xlabel(r"$\log_{10} N_{\mathrm{HI}}$")
    axes[1].set_ylabel("Count")
    axes[1].set_title("Positive-window logNHI")
    axes[1].grid(True, alpha=0.2)

    axes[2].hist(y_offset[pos], bins=40, color="#1b9e77", alpha=0.85, edgecolor="none")
    axes[2].set_xlabel("Offset [pixels]")
    axes[2].set_ylabel("Count")
    axes[2].set_title("Positive-window center offset")
    axes[2].grid(True, alpha=0.2)

    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Build a balanced sliding-window dataset from synthetic DLA injections. "
            "Outputs NPZ tensors for JAX classifier training."
        )
    )
    parser.add_argument("--injections-npz", type=Path, default=Path("recovery/plots/synthetic_dla_injections.npz"))
    parser.add_argument("--outdir", type=Path, default=Path("recovery/plots/window_classifier"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--window-size", type=int, default=257, help="Must be odd.")
    parser.add_argument("--forest-rest-min-aa", type=float, default=1040.0)
    parser.add_argument("--forest-rest-max-aa", type=float, default=1200.0)
    parser.add_argument("--n-pos-windows", type=int, default=20000)
    parser.add_argument("--n-neg-windows", type=int, default=20000)
    parser.add_argument(
        "--positive-center-jitter-pix",
        type=int,
        default=10,
        help="Random jitter around true absorber center for positive windows.",
    )
    parser.add_argument(
        "--negative-exclusion-pix",
        type=int,
        default=60,
        help="When source has a DLA, negative windows must be at least this far from true center.",
    )
    parser.add_argument(
        "--hard-negative-frac",
        type=float,
        default=0.1,
        help="Fraction of negative windows sampled near true DLA centers (hard negatives).",
    )
    parser.add_argument(
        "--hard-negative-min-pix",
        type=int,
        default=25,
        help="Minimum pixel offset from true DLA center for hard negatives.",
    )
    parser.add_argument(
        "--hard-negative-max-pix",
        type=int,
        default=35,
        help="Maximum pixel offset from true DLA center for hard negatives.",
    )
    parser.add_argument(
        "--soft-positive-sigma-pix",
        type=float,
        default=4.0,
        help="Sigma of Gaussian soft-target weighting for positive class labels vs center offset.",
    )
    parser.add_argument(
        "--soft-positive-floor",
        type=float,
        default=0.2,
        help="Minimum soft class target for positive windows.",
    )
    parser.add_argument("--min-valid-frac", type=float, default=0.8)
    parser.add_argument("--add-smoothed-t-channels", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--smooth-widths-pix", type=int, nargs="*", default=[3, 7, 15])
    args = parser.parse_args()

    if int(args.window_size) % 2 != 1:
        raise ValueError("--window-size must be odd.")

    if not Path(args.injections_npz).exists():
        raise FileNotFoundError(f"Missing injections file: {args.injections_npz}")

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(args.seed))

    inj = np.load(args.injections_npz, allow_pickle=True)
    lam = np.asarray(inj["lambda_rest_aa"], dtype=np.float32)
    flux = np.asarray(inj["flux_noisy"], dtype=np.float32)
    err = np.asarray(inj["err"], dtype=np.float32)
    cont = np.asarray(inj["continuum"], dtype=np.float32)
    weight = np.asarray(inj["weight"], dtype=np.float32)
    has_dla = np.asarray(inj["has_dla"], dtype=np.int8) > 0
    lognhi = np.asarray(inj["log_nhi"], dtype=np.float32)
    center_aa = np.asarray(inj["center_rest_aa"], dtype=np.float32)
    is_lls = np.asarray(inj["is_lls"], dtype=np.int8) > 0
    source_idx = np.asarray(inj["source_index"], dtype=np.int32)
    source_name = np.asarray(inj["source_name"], dtype=object)

    n_spec, n_lam = flux.shape
    half = int(args.window_size) // 2
    forest = (lam >= float(args.forest_rest_min_aa)) & (lam <= float(args.forest_rest_max_aa))
    forest_idx = np.where(forest)[0]
    forest_idx = forest_idx[(forest_idx >= half) & (forest_idx < (n_lam - half))]
    if forest_idx.size == 0:
        raise RuntimeError("No valid forest center indices for the chosen window size.")

    valid_pix = np.isfinite(flux) & np.isfinite(err) & np.isfinite(cont) & (err > 0) & (np.abs(cont) > 0) & (weight > 0)
    center_idx_true = np.full(n_spec, -1, dtype=np.int32)
    pos_spec_idx = np.where(has_dla & np.isfinite(center_aa) & np.isfinite(lognhi))[0]
    for i in pos_spec_idx.tolist():
        ci = _closest_index(lam, float(center_aa[i]))
        if half <= ci < (n_lam - half):
            center_idx_true[i] = int(ci)

    # Precompute derived channels.
    t = np.full_like(flux, np.nan, dtype=np.float32)
    sigma_t = np.full_like(err, np.nan, dtype=np.float32)
    good = valid_pix
    t[good] = (flux[good] / cont[good]).astype(np.float32)
    sigma_t[good] = (err[good] / np.abs(cont[good])).astype(np.float32)
    t = np.where(np.isfinite(t), np.clip(t, -0.5, 2.0), np.nan).astype(np.float32)
    logerr = _safe_log10_err(err)

    smoothed_channels: list[np.ndarray] = []
    if bool(args.add_smoothed_t_channels):
        for k in [int(v) for v in args.smooth_widths_pix]:
            if k <= 1:
                continue
            arr = np.full_like(t, np.nan, dtype=np.float32)
            for i in range(n_spec):
                arr[i] = _weighted_smooth(t[i], good[i], k)
            smoothed_channels.append(arr)

    n_ch = 5 + len(smoothed_channels)  # flux, err, t, sigma_t, valid_mask, optional smooth t's
    n_pos = int(args.n_pos_windows)
    n_neg = int(args.n_neg_windows)
    n_tot = n_pos + n_neg

    x = np.zeros((n_tot, int(args.window_size), n_ch), dtype=np.float32)
    y_cls = np.zeros((n_tot,), dtype=np.int8)
    y_cls_soft = np.zeros((n_tot,), dtype=np.float32)
    y_offset_pix = np.zeros((n_tot,), dtype=np.float32)
    y_lognhi = np.full((n_tot,), np.nan, dtype=np.float32)
    y_reg_mask = np.zeros((n_tot,), dtype=np.float32)
    meta_spec = np.full((n_tot,), -1, dtype=np.int32)
    meta_center_idx = np.full((n_tot,), -1, dtype=np.int32)
    meta_true_idx = np.full((n_tot,), -1, dtype=np.int32)
    meta_is_lls = np.zeros((n_tot,), dtype=np.int8)
    meta_source_index = np.full((n_tot,), -1, dtype=np.int32)
    meta_source_name = np.full((n_tot,), "", dtype=object)

    min_valid = float(args.min_valid_frac)
    soft_sigma = float(args.soft_positive_sigma_pix)
    soft_floor = float(np.clip(args.soft_positive_floor, 0.0, 1.0))

    def _fill_row(row: int, spec_i: int, center_i: int, cls: int) -> bool:
        lo = center_i - half
        hi = center_i + half + 1
        if lo < 0 or hi > n_lam:
            return False
        valid_w = valid_pix[spec_i, lo:hi]
        if float(np.mean(valid_w.astype(np.float32))) < min_valid:
            return False

        feat = np.zeros((int(args.window_size), n_ch), dtype=np.float32)
        feat[:, 0] = np.nan_to_num(flux[spec_i, lo:hi], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        feat[:, 1] = np.nan_to_num(logerr[spec_i, lo:hi], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        feat[:, 2] = np.nan_to_num(t[spec_i, lo:hi], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        feat[:, 3] = np.nan_to_num(sigma_t[spec_i, lo:hi], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        feat[:, 4] = valid_w.astype(np.float32)
        for k, ch in enumerate(smoothed_channels):
            feat[:, 5 + k] = np.nan_to_num(ch[spec_i, lo:hi], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

        x[row] = feat
        y_cls[row] = np.int8(cls)
        y_cls_soft[row] = float(cls)
        meta_spec[row] = int(spec_i)
        meta_center_idx[row] = int(center_i)
        meta_source_index[row] = int(source_idx[spec_i])
        meta_source_name[row] = str(source_name[spec_i])
        if cls == 1:
            true_idx = int(center_idx_true[spec_i])
            if true_idx < 0:
                return False
            y_offset_pix[row] = float(true_idx - center_i)
            y_lognhi[row] = float(lognhi[spec_i])
            y_reg_mask[row] = 1.0
            meta_true_idx[row] = true_idx
            meta_is_lls[row] = np.int8(is_lls[spec_i])
            if soft_sigma > 0:
                off = float(y_offset_pix[row])
                y_soft = float(np.exp(-0.5 * np.square(off / soft_sigma)))
                y_cls_soft[row] = float(np.clip(max(soft_floor, y_soft), 0.0, 1.0))
            else:
                y_cls_soft[row] = 1.0
        return True

    # Positive windows.
    pos_candidates = np.where(center_idx_true >= 0)[0]
    if pos_candidates.size == 0:
        raise RuntimeError("No positive spectra with valid DLA centers in injections file.")

    row = 0
    attempts = 0
    max_attempts = max(100000, 50 * n_pos)
    while row < n_pos and attempts < max_attempts:
        attempts += 1
        si = int(rng.choice(pos_candidates))
        ci_true = int(center_idx_true[si])
        jitter = int(rng.integers(-int(args.positive_center_jitter_pix), int(args.positive_center_jitter_pix) + 1))
        ci = ci_true + jitter
        if ci < half or ci >= (n_lam - half):
            continue
        if not forest[ci]:
            continue
        if _fill_row(row, si, ci, cls=1):
            row += 1
    if row < n_pos:
        raise RuntimeError(f"Could only build {row} positive windows (requested {n_pos}).")

    # Negative windows.
    neg_start = row
    n_hard_target = int(round(float(np.clip(args.hard_negative_frac, 0.0, 1.0)) * float(n_neg)))
    n_hard_target = int(np.clip(n_hard_target, 0, n_neg))
    hard_candidates = np.where(center_idx_true >= 0)[0]
    hard_built = 0
    if n_hard_target > 0 and hard_candidates.size > 0:
        attempts = 0
        max_attempts = max(100000, 80 * n_hard_target)
        dmin = int(max(1, args.hard_negative_min_pix))
        dmax = int(max(dmin, args.hard_negative_max_pix))
        while (hard_built < n_hard_target) and (attempts < max_attempts) and (row < (n_pos + n_neg)):
            attempts += 1
            si = int(rng.choice(hard_candidates))
            true_idx = int(center_idx_true[si])
            if true_idx < 0:
                continue
            sign = -1 if rng.random() < 0.5 else 1
            delta = int(rng.integers(dmin, dmax + 1))
            ci = int(true_idx + sign * delta)
            if ci < half or ci >= (n_lam - half):
                continue
            if not bool(forest[ci]):
                continue
            if _fill_row(row, si, ci, cls=0):
                row += 1
                hard_built += 1

    attempts = 0
    max_attempts = max(100000, 50 * n_neg)
    while row < (n_pos + n_neg) and attempts < max_attempts:
        attempts += 1
        si = int(rng.integers(0, n_spec))
        ci = int(rng.choice(forest_idx))

        true_idx = int(center_idx_true[si])
        if true_idx >= 0 and abs(ci - true_idx) < int(args.negative_exclusion_pix):
            continue

        if _fill_row(row, si, ci, cls=0):
            row += 1
    if row < (n_pos + n_neg):
        raise RuntimeError(f"Could only build {row - neg_start} negative windows (requested {n_neg}).")

    # Shuffle once.
    perm = rng.permutation(n_tot)
    x = x[perm]
    y_cls = y_cls[perm]
    y_cls_soft = y_cls_soft[perm]
    y_offset_pix = y_offset_pix[perm]
    y_lognhi = y_lognhi[perm]
    y_reg_mask = y_reg_mask[perm]
    meta_spec = meta_spec[perm]
    meta_center_idx = meta_center_idx[perm]
    meta_true_idx = meta_true_idx[perm]
    meta_is_lls = meta_is_lls[perm]
    meta_source_index = meta_source_index[perm]
    meta_source_name = meta_source_name[perm]

    out_npz = outdir / "window_dataset.npz"
    np.savez_compressed(
        out_npz,
        x=x.astype(np.float32),
        y_cls=y_cls.astype(np.int8),
        y_cls_soft=y_cls_soft.astype(np.float32),
        y_offset_pix=y_offset_pix.astype(np.float32),
        y_lognhi=y_lognhi.astype(np.float32),
        y_reg_mask=y_reg_mask.astype(np.float32),
        meta_spec=meta_spec.astype(np.int32),
        meta_center_idx=meta_center_idx.astype(np.int32),
        meta_true_idx=meta_true_idx.astype(np.int32),
        meta_is_lls=meta_is_lls.astype(np.int8),
        meta_source_index=meta_source_index.astype(np.int32),
        meta_source_name=np.asarray(meta_source_name, dtype=object),
        lambda_rest_aa=lam.astype(np.float32),
        window_size=np.int32(args.window_size),
        n_channels=np.int32(n_ch),
    )

    _plot_label_hist(outdir / "window_dataset_label_hist.png", y_cls=y_cls, y_lognhi=y_lognhi, y_offset=y_offset_pix)

    summary = {
        "config": {
            "injections_npz": str(args.injections_npz),
            "seed": int(args.seed),
            "window_size": int(args.window_size),
            "forest_rest_min_aa": float(args.forest_rest_min_aa),
            "forest_rest_max_aa": float(args.forest_rest_max_aa),
            "n_pos_windows": int(n_pos),
            "n_neg_windows": int(n_neg),
            "positive_center_jitter_pix": int(args.positive_center_jitter_pix),
            "negative_exclusion_pix": int(args.negative_exclusion_pix),
            "hard_negative_frac": float(np.clip(args.hard_negative_frac, 0.0, 1.0)),
            "hard_negative_min_pix": int(args.hard_negative_min_pix),
            "hard_negative_max_pix": int(args.hard_negative_max_pix),
            "soft_positive_sigma_pix": float(args.soft_positive_sigma_pix),
            "soft_positive_floor": float(np.clip(args.soft_positive_floor, 0.0, 1.0)),
            "min_valid_frac": float(args.min_valid_frac),
            "add_smoothed_t_channels": bool(args.add_smoothed_t_channels),
            "smooth_widths_pix": [int(v) for v in args.smooth_widths_pix],
        },
        "dataset": {
            "n_windows": int(n_tot),
            "n_channels": int(n_ch),
            "n_positive": int(np.sum(y_cls > 0)),
            "n_negative": int(np.sum(y_cls == 0)),
            "n_hard_negative_target": int(n_hard_target),
            "n_hard_negative_built": int(hard_built),
            "positive_soft_label_percentiles": {
                "p05": float(jnp.nanpercentile(jnp.asarray(y_cls_soft[y_cls > 0]), 5.0)),
                "p50": float(jnp.nanpercentile(jnp.asarray(y_cls_soft[y_cls > 0]), 50.0)),
                "p95": float(jnp.nanpercentile(jnp.asarray(y_cls_soft[y_cls > 0]), 95.0)),
            },
            "positive_lognhi_percentiles": {
                "p05": float(jnp.nanpercentile(jnp.asarray(y_lognhi[y_cls > 0]), 5.0)),
                "p50": float(jnp.nanpercentile(jnp.asarray(y_lognhi[y_cls > 0]), 50.0)),
                "p95": float(jnp.nanpercentile(jnp.asarray(y_lognhi[y_cls > 0]), 95.0)),
            },
        },
        "outputs": {
            "window_dataset_npz": str(out_npz),
            "label_hist_png": str(outdir / "window_dataset_label_hist.png"),
        },
    }
    out_summary = outdir / "window_dataset_summary.json"
    out_summary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"Wrote: {out_npz}")
    print(f"Wrote: {out_summary}")
    print(f"Wrote: {outdir / 'window_dataset_label_hist.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
