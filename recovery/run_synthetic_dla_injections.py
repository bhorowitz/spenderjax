#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.table import Table
from astropy.units import UnitsWarning
from scipy.special import wofz

# Ensure repo-root imports work when executed as `python recovery/run_synthetic_dla_injections.py`.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from spenderjax_lbg.latis_data import load_latis_lbg_restframe


def _as_str_array(col: np.ndarray) -> np.ndarray:
    out: list[str] = []
    for val in col:
        if isinstance(val, (bytes, bytearray)):
            out.append(val.decode(errors="replace"))
        else:
            out.append(str(val))
    return np.asarray(out, dtype=object)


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


def _decode_names(x: np.ndarray) -> np.ndarray:
    out = []
    for val in x:
        if isinstance(val, (bytes, bytearray)):
            out.append(val.decode(errors="replace"))
        else:
            out.append(str(val))
    return np.asarray(out, dtype=object)


def _load_spender_continuum(
    npz_path: Path,
    names_target: np.ndarray,
    lambda_rest_target: np.ndarray,
) -> tuple[np.ndarray, int]:
    payload = np.load(npz_path)
    if "names" not in payload or "lambda_rest_aa" not in payload or "recon_flux_norm" not in payload:
        raise ValueError(
            f"{npz_path} does not have expected arrays: names, lambda_rest_aa, recon_flux_norm"
        )

    recon_names = _decode_names(np.asarray(payload["names"]))
    recon_lambda = np.asarray(payload["lambda_rest_aa"], dtype=np.float32)
    recon_flux = np.asarray(payload["recon_flux_norm"], dtype=np.float32)
    name_to_idx = {name: idx for idx, name in enumerate(recon_names.tolist())}

    out = np.full((len(names_target), len(lambda_rest_target)), np.nan, dtype=np.float32)
    n_matched = 0
    lam_match = (
        recon_lambda.shape == lambda_rest_target.shape
        and np.allclose(recon_lambda, lambda_rest_target, rtol=0.0, atol=1e-6)
    )

    for i, name in enumerate(names_target.tolist()):
        idx = name_to_idx.get(name)
        if idx is None:
            continue
        spec = recon_flux[idx]
        if lam_match:
            out[i] = spec.astype(np.float32, copy=False)
        else:
            out[i] = np.interp(
                lambda_rest_target.astype(np.float64),
                recon_lambda.astype(np.float64),
                spec.astype(np.float64),
                left=np.nan,
                right=np.nan,
            ).astype(np.float32)
        n_matched += 1
    return out, n_matched


def _voigt_transmission_grid(
    lambda_rest_aa: np.ndarray,
    centers_rest_aa: np.ndarray,
    log_nhi: np.ndarray,
    *,
    b_kms: float,
    chunk_size: int = 256,
) -> np.ndarray:
    """
    Compute Ly-alpha transmission for a batch of absorbers with Voigt profiles.
    Uses scipy.special.wofz for stable complex error function evaluation.
    """
    if centers_rest_aa.size == 0:
        return np.ones((0, lambda_rest_aa.size), dtype=np.float32)

    lya_aa = 1215.67
    f_lya = 0.4164
    gamma_lya = 6.265e8  # s^-1
    c_kms = 2.99792458e5

    # Damping parameter a = Gamma * lambda0 / (4 pi b), with lambda0 in cm and b in cm/s.
    lambda0_cm = lya_aa * 1e-8
    b_cms = float(b_kms) * 1e5
    a_param = (gamma_lya * lambda0_cm) / (4.0 * np.pi * b_cms)

    # Standard line-center coefficient for Voigt optical depth.
    # tau = 1.497e-15 * NHI * (f * lambda0 / b_kms) * H(a, u)
    coeff = 1.497e-15 * (f_lya * lya_aa / float(b_kms))

    lam = np.asarray(lambda_rest_aa, dtype=np.float64)[None, :]
    centers = np.asarray(centers_rest_aa, dtype=np.float64)
    nhi = np.power(10.0, np.asarray(log_nhi, dtype=np.float64))

    trans = np.ones((centers.size, lambda_rest_aa.size), dtype=np.float32)
    for i0 in range(0, centers.size, int(chunk_size)):
        sl = slice(i0, min(centers.size, i0 + int(chunk_size)))
        cen = centers[sl][:, None]
        u = (c_kms / float(b_kms)) * ((lam / cen) - 1.0)
        h = np.real(wofz(u + 1j * a_param)) / np.sqrt(np.pi)
        tau = coeff * nhi[sl][:, None] * h
        trans[sl] = np.exp(-tau).astype(np.float32)
    return trans


def _sample_lognhi_powerlaw(
    rng: np.random.Generator,
    n: int,
    *,
    lognhi_min: float,
    lognhi_max: float,
    slope: float,
) -> np.ndarray:
    """
    Sample logNHI with density p(x) ∝ 10^{-slope * (x - xmin)} on [xmin, xmax].
    slope=0 reduces to uniform in logNHI.
    """
    if n <= 0:
        return np.asarray([], dtype=np.float32)
    x0 = float(lognhi_min)
    x1 = float(lognhi_max)
    s = float(slope)
    u = rng.random(int(n)).astype(np.float64)
    if abs(s) < 1e-8:
        return rng.uniform(x0, x1, size=int(n)).astype(np.float32)
    denom = 1.0 - 10.0 ** (-s * (x1 - x0))
    z = 1.0 - u * denom
    x = x0 - np.log10(np.clip(z, 1e-12, 1.0)) / s
    return x.astype(np.float32)


def _forest_transmission_doppler(
    *,
    rng: np.random.Generator,
    lambda_rest_aa: np.ndarray,
    z_src: np.ndarray,
    forest_min_aa: float,
    forest_max_aa: float,
    density_per_100aa: float,
    z_gamma: float,
    lognhi_min: float,
    lognhi_max: float,
    lognhi_slope: float,
    b_kms_min: float,
    b_kms_max: float,
    b_kms_median: float,
    b_kms_scatter_ln: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate a Ly-alpha forest-like transmission field as a superposition of many narrow
    Doppler-broadened absorbers (Voigt with negligible damping for low-N systems).
    """
    n_spec = int(len(z_src))
    n_lam = int(len(lambda_rest_aa))
    out = np.ones((n_spec, n_lam), dtype=np.float32)
    n_lines = np.zeros((n_spec,), dtype=np.int32)

    lya_aa = 1215.67
    f_lya = 0.4164
    c_kms = 2.99792458e5
    lam = np.asarray(lambda_rest_aa, dtype=np.float64)[None, :]

    width_aa = max(0.0, float(forest_max_aa) - float(forest_min_aa))
    mean_base = float(density_per_100aa) * (width_aa / 100.0)

    for i in range(n_spec):
        z = float(z_src[i])
        z_scale = ((1.0 + z) / 3.5) ** float(z_gamma)
        mean_i = max(0.0, mean_base * z_scale)
        n_i = int(rng.poisson(mean_i))
        n_lines[i] = n_i
        if n_i <= 0:
            continue

        centers = rng.uniform(float(forest_min_aa), float(forest_max_aa), size=n_i).astype(np.float64)
        lognhi = _sample_lognhi_powerlaw(
            rng,
            n_i,
            lognhi_min=float(lognhi_min),
            lognhi_max=float(lognhi_max),
            slope=float(lognhi_slope),
        ).astype(np.float64)
        nhi = np.power(10.0, lognhi)

        b = rng.lognormal(mean=np.log(float(b_kms_median)), sigma=float(b_kms_scatter_ln), size=n_i).astype(np.float64)
        b = np.clip(b, float(b_kms_min), float(b_kms_max))

        # Doppler-core approximation for Ly-alpha forest lines.
        u = (c_kms / b[:, None]) * ((lam / centers[:, None]) - 1.0)
        h = np.exp(-np.square(u))
        coeff = 1.497e-15 * (f_lya * lya_aa / b)
        tau = np.sum(coeff[:, None] * nhi[:, None] * h, axis=0)
        out[i] = np.exp(-np.clip(tau, 0.0, 20.0)).astype(np.float32)

    return out, n_lines


def _plot_histogram(path: Path, x: np.ndarray, *, xlabel: str, title: str) -> None:
    fig, ax = plt.subplots(1, 1, figsize=(8.0, 5.0))
    finite = x[np.isfinite(x)]
    if finite.size > 0:
        ax.hist(finite, bins=50, color="#377eb8", alpha=0.85, edgecolor="none")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Count")
    ax.set_title(title)
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _plot_examples(
    path: Path,
    lambda_rest_aa: np.ndarray,
    continuum: np.ndarray,
    flux_true: np.ndarray,
    flux_noisy: np.ndarray,
    err: np.ndarray,
    has_dla: np.ndarray,
    log_nhi: np.ndarray,
    centers: np.ndarray,
    *,
    n_show: int = 12,
) -> None:
    n = int(min(max(n_show, 1), flux_noisy.shape[0]))
    idx = np.linspace(0, flux_noisy.shape[0] - 1, n, dtype=int)

    fig, axes = plt.subplots(n, 1, figsize=(12.0, 2.0 * n), sharex=True)
    if n == 1:
        axes = np.asarray([axes])

    for ax, i in zip(axes, idx.tolist()):
        ax.plot(lambda_rest_aa, flux_noisy[i], color="0.25", lw=1.0, label="Noisy")
        ax.plot(lambda_rest_aa, flux_true[i], color="#d95f02", lw=1.0, alpha=0.9, label="Injected truth")
        ax.plot(lambda_rest_aa, continuum[i], color="#377eb8", lw=1.0, alpha=0.8, label="Continuum")
        ax.fill_between(
            lambda_rest_aa,
            flux_true[i] - err[i],
            flux_true[i] + err[i],
            color="0.35",
            alpha=0.08,
            linewidth=0,
        )
        if has_dla[i]:
            ax.axvline(float(centers[i]), color="#984ea3", ls="--", lw=1.0, alpha=0.8)
            ax.set_title(f"sample {i}: DLA, logNHI={log_nhi[i]:.2f}, center={centers[i]:.1f}A")
        else:
            ax.set_title(f"sample {i}: no DLA")
        ax.set_ylim(-0.3, 1.6)
        ax.grid(True, alpha=0.2)

    axes[0].legend(loc="upper right", ncols=3, fontsize=8, frameon=False)
    axes[-1].set_xlabel(r"Source rest wavelength [$\AA$]")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _plot_mean_transmission(
    path: Path,
    lambda_rest_aa: np.ndarray,
    transmission: np.ndarray,
    has_dla: np.ndarray,
    centers: np.ndarray,
    log_nhi: np.ndarray,
) -> None:
    mask = has_dla.astype(bool)
    if not np.any(mask):
        fig, ax = plt.subplots(1, 1, figsize=(8.0, 4.5))
        ax.text(0.5, 0.5, "No positive injections in this run.", ha="center", va="center")
        ax.axis("off")
        fig.tight_layout()
        fig.savefig(path, dpi=200)
        plt.close(fig)
        return

    bins = [(20.3, 20.7), (20.7, 21.1), (21.1, 22.2)]
    c_kms = 2.99792458e5
    v_grid = np.linspace(-6000.0, 6000.0, 1201, dtype=np.float32)

    fig, ax = plt.subplots(1, 1, figsize=(8.5, 5.0))
    for lo, hi in bins:
        sel = mask & (log_nhi >= lo) & (log_nhi < hi) & np.isfinite(centers)
        if np.count_nonzero(sel) < 5:
            continue
        tsel = transmission[sel]
        csel = centers[sel]
        t_interp = np.full((tsel.shape[0], v_grid.size), np.nan, dtype=np.float32)
        for i in range(tsel.shape[0]):
            vel = c_kms * ((lambda_rest_aa / float(csel[i])) - 1.0)
            t_interp[i] = np.interp(v_grid, vel.astype(np.float64), tsel[i].astype(np.float64), left=np.nan, right=np.nan).astype(np.float32)
        mean_t = np.nanmean(t_interp, axis=0)
        ax.plot(v_grid, mean_t, lw=1.4, label=f"{lo:.1f} <= logNHI < {hi:.1f} (N={np.count_nonzero(sel)})")

    ax.axvline(0.0, color="0.4", lw=1.0, ls=":")
    ax.axhline(1.0, color="0.6", lw=1.0)
    ax.set_xlabel("Velocity from injected center [km/s]")
    ax.set_ylabel("Mean transmission")
    ax.set_title("Injected DLA transmission templates (binned by logNHI)")
    ax.grid(True, alpha=0.2)
    ax.set_ylim(-0.05, 1.05)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Generate synthetic DLA injections for LBG spectra in a JAX-first workflow. "
            "Outputs a training-ready NPZ plus QA plots in recovery/plots."
        )
    )
    parser.add_argument("--datadir", type=Path, default=Path("latis_v1.0"))
    parser.add_argument("--outdir", type=Path, default=Path("recovery/plots"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--qso-exclude-file", type=Path, default=Path("QSO.txt"))
    parser.add_argument(
        "--continuum-mode",
        type=str,
        default="spenderjax",
        choices=["model_mfr", "spenderjax"],
        help="Continuum baseline for injections.",
    )
    parser.add_argument(
        "--spender-recon-npz",
        type=Path,
        default=Path("examples/lbg_t3/final_reconstructions/reconstructions.npz"),
        help="Required when --continuum-mode spenderjax.",
    )
    parser.add_argument("--n-samples", type=int, default=12000)
    parser.add_argument("--positive-frac", type=float, default=0.5)
    parser.add_argument("--forest-rest-min-aa", type=float, default=1040.0)
    parser.add_argument("--forest-rest-max-aa", type=float, default=1200.0)
    parser.add_argument(
        "--edge-buffer-aa",
        type=float,
        default=10.0,
        help=(
            "Per-spectrum rest-frame buffer from valid data edges when sampling DLA centers. "
            "Prevents fitting/injecting DLAs fully outside supported wavelength coverage."
        ),
    )
    parser.add_argument("--min-forest-pix", type=int, default=60)
    parser.add_argument("--lognhi-min-dla", type=float, default=20.3)
    parser.add_argument("--lognhi-max-dla", type=float, default=22.2)
    parser.add_argument(
        "--lls-frac",
        type=float,
        default=0.05,
        help="Fraction of positive samples drawn from a lower-column LLS/SLLS range for minimal robustness tests.",
    )
    parser.add_argument("--lognhi-min-lls", type=float, default=19.0)
    parser.add_argument("--lognhi-max-lls", type=float, default=20.3)
    parser.add_argument("--b-kms", type=float, default=30.0, help="Doppler parameter used in Voigt profile generation.")
    parser.add_argument("--noise-scale", type=float, default=1.01, help="Scale factor on empirical per-pixel error arrays.")
    parser.add_argument(
        "--add-forest-lines",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="If true, inject additional Ly-alpha-forest-like narrow absorption lines.",
    )
    parser.add_argument(
        "--forest-line-density-per-100aa",
        type=float,
        default=200.0,
        help="Mean number of forest lines per 100A in source rest-frame (before z-scaling).",
    )
    parser.add_argument(
        "--forest-line-z-gamma",
        type=float,
        default=2.0,
        help="Redshift evolution exponent for line density: ((1+z)/3.5)^gamma.",
    )
    parser.add_argument("--forest-line-lognhi-min", type=float, default=12.5)
    parser.add_argument("--forest-line-lognhi-max", type=float, default=18.0)
    parser.add_argument(
        "--forest-line-lognhi-slope",
        type=float,
        default=0.55,
        help="Slope for p(logNHI) ∝ 10^{-slope*(logNHI-logNHI_min)}.",
    )
    parser.add_argument("--forest-line-b-kms-min", type=float, default=12.0)
    parser.add_argument("--forest-line-b-kms-max", type=float, default=55.0)
    parser.add_argument("--forest-line-b-kms-median", type=float, default=28.0)
    parser.add_argument("--forest-line-b-kms-scatter-ln", type=float, default=0.25)
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    qso_path = _resolve_qso_path(Path(args.qso_exclude_file))
    qso_exclude = qso_path if qso_path is not None else None

    dataset = load_latis_lbg_restframe(
        datadir=Path(args.datadir),
        qso_exclude_file=qso_exclude,
        max_spectra=None,
        seed=int(args.seed),
    )
    lambda_rest = np.asarray(dataset.lambda_rest_aa, dtype=np.float32)
    names = np.asarray(dataset.names, dtype=object)
    z_src = np.asarray(dataset.z, dtype=np.float32)
    flux_obs = np.asarray(dataset.flux, dtype=np.float32)
    err_obs = np.asarray(dataset.err, dtype=np.float32)
    weight = np.asarray(dataset.weight, dtype=np.float32)
    model_mfr = np.asarray(dataset.model_mfr, dtype=np.float32)

    if str(args.continuum_mode) == "model_mfr":
        continuum = np.asarray(model_mfr, dtype=np.float32)
        n_recon_matched = int(len(names))
    else:
        if not Path(args.spender_recon_npz).exists():
            raise FileNotFoundError(f"SpenderJAX reconstruction file not found: {args.spender_recon_npz}")
        continuum_sp, n_recon_matched = _load_spender_continuum(
            Path(args.spender_recon_npz),
            names_target=names,
            lambda_rest_target=lambda_rest,
        )
        fallback = np.isfinite(continuum_sp).sum(axis=1) < int(args.min_forest_pix)
        continuum = np.where(fallback[:, None], model_mfr, continuum_sp).astype(np.float32)

    forest = (lambda_rest >= float(args.forest_rest_min_aa)) & (lambda_rest <= float(args.forest_rest_max_aa))
    finite_cont = np.isfinite(continuum) & np.isfinite(err_obs) & (err_obs > 0) & (weight > 0)
    n_forest_valid = np.sum(finite_cont & forest[None, :], axis=1)
    valid_source = n_forest_valid >= int(args.min_forest_pix)
    valid_idx = np.where(valid_source)[0]
    if valid_idx.size == 0:
        raise RuntimeError("No spectra pass source validity cuts for injection.")

    rng = np.random.default_rng(int(args.seed))
    n_samples = int(args.n_samples)
    has_dla = rng.random(n_samples) < float(args.positive_frac)
    is_lls = np.zeros(n_samples, dtype=bool)
    pos_idx = np.where(has_dla)[0]
    if pos_idx.size > 0 and float(args.lls_frac) > 0:
        is_lls[pos_idx] = rng.random(pos_idx.size) < float(args.lls_frac)

    # Per-source valid wavelength range for buffered center sampling.
    lam_min = np.full((len(names),), np.nan, dtype=np.float32)
    lam_max = np.full((len(names),), np.nan, dtype=np.float32)
    for i in range(len(names)):
        ok = finite_cont[i]
        if not np.any(ok):
            continue
        lam_i = lambda_rest[ok]
        lam_min[i] = np.nanmin(lam_i)
        lam_max[i] = np.nanmax(lam_i)

    center_low = np.maximum(float(args.forest_rest_min_aa), lam_min + float(args.edge_buffer_aa))
    center_high = np.minimum(float(args.forest_rest_max_aa), lam_max - float(args.edge_buffer_aa))
    valid_center_source = valid_source & np.isfinite(center_low) & np.isfinite(center_high) & (center_high > center_low)
    valid_center_idx = np.where(valid_center_source)[0]
    if np.any(has_dla) and valid_center_idx.size == 0:
        raise RuntimeError("No sources satisfy buffered center-sampling constraints for positive injections.")

    src_idx = np.empty((n_samples,), dtype=np.int32)
    neg_idx = np.where(~has_dla)[0]
    if neg_idx.size > 0:
        src_idx[neg_idx] = rng.choice(valid_idx, size=neg_idx.size, replace=True).astype(np.int32)
    if pos_idx.size > 0:
        src_idx[pos_idx] = rng.choice(valid_center_idx, size=pos_idx.size, replace=True).astype(np.int32)

    log_nhi = np.full(n_samples, np.nan, dtype=np.float32)
    if pos_idx.size > 0:
        pos_lls = pos_idx[is_lls[pos_idx]]
        pos_dla = pos_idx[~is_lls[pos_idx]]
        if pos_lls.size > 0:
            log_nhi[pos_lls] = rng.uniform(float(args.lognhi_min_lls), float(args.lognhi_max_lls), size=pos_lls.size).astype(np.float32)
        if pos_dla.size > 0:
            log_nhi[pos_dla] = rng.uniform(float(args.lognhi_min_dla), float(args.lognhi_max_dla), size=pos_dla.size).astype(np.float32)

    # Draw absorber centers in source-rest frame, confined to the forest window.
    center_rest = np.full(n_samples, np.nan, dtype=np.float32)
    if pos_idx.size > 0:
        low = center_low[src_idx[pos_idx]].astype(np.float64)
        high = center_high[src_idx[pos_idx]].astype(np.float64)
        center_rest[pos_idx] = (low + rng.random(pos_idx.size) * (high - low)).astype(np.float32)
    z_abs = np.full(n_samples, np.nan, dtype=np.float32)
    z_abs[pos_idx] = (
        center_rest[pos_idx] * (1.0 + z_src[src_idx[pos_idx]]) / 1215.67 - 1.0
    ).astype(np.float32)

    transmission_dla = np.ones((n_samples, lambda_rest.size), dtype=np.float32)
    if pos_idx.size > 0:
        trans_pos = _voigt_transmission_grid(
            lambda_rest_aa=lambda_rest,
            centers_rest_aa=center_rest[pos_idx],
            log_nhi=log_nhi[pos_idx],
            b_kms=float(args.b_kms),
        )
        transmission_dla[pos_idx] = trans_pos

    if bool(args.add_forest_lines):
        transmission_forest, n_forest_lines = _forest_transmission_doppler(
            rng=rng,
            lambda_rest_aa=lambda_rest,
            z_src=z_src[src_idx],
            forest_min_aa=float(args.forest_rest_min_aa),
            forest_max_aa=float(args.forest_rest_max_aa),
            density_per_100aa=float(args.forest_line_density_per_100aa),
            z_gamma=float(args.forest_line_z_gamma),
            lognhi_min=float(args.forest_line_lognhi_min),
            lognhi_max=float(args.forest_line_lognhi_max),
            lognhi_slope=float(args.forest_line_lognhi_slope),
            b_kms_min=float(args.forest_line_b_kms_min),
            b_kms_max=float(args.forest_line_b_kms_max),
            b_kms_median=float(args.forest_line_b_kms_median),
            b_kms_scatter_ln=float(args.forest_line_b_kms_scatter_ln),
        )
    else:
        transmission_forest = np.ones((n_samples, lambda_rest.size), dtype=np.float32)
        n_forest_lines = np.zeros((n_samples,), dtype=np.int32)

    transmission_total = (transmission_dla * transmission_forest).astype(np.float32)

    continuum_s = continuum[src_idx].astype(np.float32)
    err_s = (err_obs[src_idx] * float(args.noise_scale)).astype(np.float32)
    flux_true = (continuum_s * transmission_total).astype(np.float32)
    noise = (rng.normal(size=flux_true.shape).astype(np.float32) * err_s).astype(np.float32)
    flux_noisy = (flux_true + noise).astype(np.float32)

    weights_s = weight[src_idx].astype(np.float32)
    flux_noisy = np.where(weights_s > 0, flux_noisy, np.nan).astype(np.float32)
    flux_true = np.where(weights_s > 0, flux_true, np.nan).astype(np.float32)
    continuum_s = np.where(weights_s > 0, continuum_s, np.nan).astype(np.float32)
    err_s = np.where(weights_s > 0, err_s, np.nan).astype(np.float32)
    transmission_dla = np.where(weights_s > 0, transmission_dla, np.nan).astype(np.float32)
    transmission_forest = np.where(weights_s > 0, transmission_forest, np.nan).astype(np.float32)
    transmission_total = np.where(weights_s > 0, transmission_total, np.nan).astype(np.float32)

    out_npz = outdir / "synthetic_dla_injections.npz"
    np.savez_compressed(
        out_npz,
        lambda_rest_aa=lambda_rest.astype(np.float32),
        source_index=src_idx.astype(np.int32),
        source_name=np.asarray(names[src_idx], dtype=object),
        z_src=z_src[src_idx].astype(np.float32),
        has_dla=has_dla.astype(np.int8),
        is_lls=is_lls.astype(np.int8),
        log_nhi=log_nhi.astype(np.float32),
        center_rest_aa=center_rest.astype(np.float32),
        z_abs=z_abs.astype(np.float32),
        continuum=continuum_s.astype(np.float32),
        transmission=transmission_total.astype(np.float32),
        transmission_dla=transmission_dla.astype(np.float32),
        transmission_forest=transmission_forest.astype(np.float32),
        n_forest_lines=n_forest_lines.astype(np.int32),
        flux_true=flux_true.astype(np.float32),
        flux_noisy=flux_noisy.astype(np.float32),
        err=err_s.astype(np.float32),
        weight=weights_s.astype(np.float32),
    )

    _plot_histogram(
        outdir / "synthetic_lognhi_hist.png",
        log_nhi[np.isfinite(log_nhi)],
        xlabel=r"$\log_{10} N_{\mathrm{HI}}$",
        title="Injected column density distribution",
    )
    _plot_histogram(
        outdir / "synthetic_zabs_hist.png",
        z_abs[np.isfinite(z_abs)],
        xlabel=r"$z_{\mathrm{abs}}$",
        title="Injected absorber redshift distribution",
    )
    _plot_mean_transmission(
        outdir / "synthetic_mean_transmission_by_nhi.png",
        lambda_rest_aa=lambda_rest,
        transmission=transmission_total,
        has_dla=has_dla,
        centers=center_rest,
        log_nhi=log_nhi,
    )
    _plot_examples(
        outdir / "synthetic_injection_examples.png",
        lambda_rest_aa=lambda_rest,
        continuum=continuum_s,
        flux_true=flux_true,
        flux_noisy=flux_noisy,
        err=err_s,
        has_dla=has_dla,
        log_nhi=log_nhi,
        centers=center_rest,
    )
    if bool(args.add_forest_lines):
        _plot_histogram(
            outdir / "synthetic_forest_line_count_hist.png",
            n_forest_lines.astype(np.float32),
            xlabel="N forest lines per spectrum",
            title="Injected Ly-alpha forest line counts",
        )

    summary = {
        "config": {
            "datadir": str(args.datadir),
            "seed": int(args.seed),
            "n_samples": int(n_samples),
            "positive_frac": float(args.positive_frac),
            "lls_frac": float(args.lls_frac),
            "continuum_mode": str(args.continuum_mode),
            "spender_recon_npz": str(args.spender_recon_npz),
            "forest_rest_min_aa": float(args.forest_rest_min_aa),
            "forest_rest_max_aa": float(args.forest_rest_max_aa),
            "min_forest_pix": int(args.min_forest_pix),
            "lognhi_min_dla": float(args.lognhi_min_dla),
            "lognhi_max_dla": float(args.lognhi_max_dla),
            "lognhi_min_lls": float(args.lognhi_min_lls),
            "lognhi_max_lls": float(args.lognhi_max_lls),
            "b_kms": float(args.b_kms),
            "noise_scale": float(args.noise_scale),
            "qso_exclude_file": str(qso_path) if qso_path is not None else None,
            "edge_buffer_aa": float(args.edge_buffer_aa),
            "add_forest_lines": bool(args.add_forest_lines),
            "forest_line_density_per_100aa": float(args.forest_line_density_per_100aa),
            "forest_line_z_gamma": float(args.forest_line_z_gamma),
            "forest_line_lognhi_min": float(args.forest_line_lognhi_min),
            "forest_line_lognhi_max": float(args.forest_line_lognhi_max),
            "forest_line_lognhi_slope": float(args.forest_line_lognhi_slope),
            "forest_line_b_kms_min": float(args.forest_line_b_kms_min),
            "forest_line_b_kms_max": float(args.forest_line_b_kms_max),
            "forest_line_b_kms_median": float(args.forest_line_b_kms_median),
            "forest_line_b_kms_scatter_ln": float(args.forest_line_b_kms_scatter_ln),
        },
        "dataset": {
            "n_lbg_source_total": int(len(names)),
            "n_valid_source": int(valid_idx.size),
            "n_valid_center_source": int(valid_center_idx.size),
            "n_spender_recon_name_matches": int(n_recon_matched),
            "n_positive": int(np.count_nonzero(has_dla)),
            "n_negative": int(np.count_nonzero(~has_dla)),
            "n_lls": int(np.count_nonzero(is_lls & has_dla)),
            "n_dla": int(np.count_nonzero((~is_lls) & has_dla)),
            "forest_line_count": {
                "mean": float(np.mean(n_forest_lines)),
                "p50": float(np.percentile(n_forest_lines, 50)),
                "p90": float(np.percentile(n_forest_lines, 90)),
                "p99": float(np.percentile(n_forest_lines, 99)),
            },
            "lognhi_percentiles_positive": {
                "p05": float(jnp.nanpercentile(jnp.asarray(log_nhi[np.isfinite(log_nhi)]), 5.0)) if np.any(np.isfinite(log_nhi)) else float("nan"),
                "p50": float(jnp.nanpercentile(jnp.asarray(log_nhi[np.isfinite(log_nhi)]), 50.0)) if np.any(np.isfinite(log_nhi)) else float("nan"),
                "p95": float(jnp.nanpercentile(jnp.asarray(log_nhi[np.isfinite(log_nhi)]), 95.0)) if np.any(np.isfinite(log_nhi)) else float("nan"),
            },
        },
        "outputs": {
            "injections_npz": str(out_npz),
            "lognhi_hist_png": str(outdir / "synthetic_lognhi_hist.png"),
            "zabs_hist_png": str(outdir / "synthetic_zabs_hist.png"),
            "mean_transmission_png": str(outdir / "synthetic_mean_transmission_by_nhi.png"),
            "examples_png": str(outdir / "synthetic_injection_examples.png"),
            "forest_line_count_hist_png": str(outdir / "synthetic_forest_line_count_hist.png") if bool(args.add_forest_lines) else None,
        },
    }
    out_summary = outdir / "synthetic_dla_injections_summary.json"
    out_summary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"Wrote: {out_npz}")
    print(f"Wrote: {out_summary}")
    print(f"Wrote: {outdir / 'synthetic_lognhi_hist.png'}")
    print(f"Wrote: {outdir / 'synthetic_zabs_hist.png'}")
    print(f"Wrote: {outdir / 'synthetic_mean_transmission_by_nhi.png'}")
    print(f"Wrote: {outdir / 'synthetic_injection_examples.png'}")
    if bool(args.add_forest_lines):
        print(f"Wrote: {outdir / 'synthetic_forest_line_count_hist.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
