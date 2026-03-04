#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from recovery.train_window_classifier import WindowCnn
from spenderjax_lbg.latis_data import load_latis_lbg_restframe

DLA_METAL_LINES: tuple[tuple[str, float], ...] = (
    ("SiII1190", 1190.42),
    ("SiII1193", 1193.29),
    ("SiII1260", 1260.42),
    ("OI1302", 1302.17),
    ("SiII1304", 1304.37),
    ("CII1334", 1334.53),
    ("SiIV1393", 1393.76),
    ("SiIV1402", 1402.77),
    ("SiII1526", 1526.71),
    ("CIV1548", 1548.20),
    ("CIV1550", 1550.78),
    ("FeII1608", 1608.45),
    ("AlII1670", 1670.79),
)


def _resolve_qso_path(path: Path) -> Path | None:
    if path.exists():
        return path
    if path.name == "QSO.txt":
        alt = path.with_name("QSO")
        if alt.exists():
            return alt
    return None


def _load_spender_reconstruction(
    spender_recon_npz: Path | None,
    *,
    names: np.ndarray,
    lambda_rest_aa: np.ndarray,
) -> tuple[np.ndarray | None, int]:
    if spender_recon_npz is None:
        return None, 0
    path = Path(spender_recon_npz)
    if not path.exists():
        return None, 0

    recon_npz = np.load(path, allow_pickle=True)
    need = {"names", "lambda_rest_aa", "recon_flux_norm"}
    if not need.issubset(set(recon_npz.files)):
        return None, 0

    names_in = np.asarray(recon_npz["names"], dtype=object)
    lam_in = np.asarray(recon_npz["lambda_rest_aa"], dtype=np.float32)
    recon_in = np.asarray(recon_npz["recon_flux_norm"], dtype=np.float32)
    if recon_in.ndim != 2:
        return None, 0

    out = np.full((len(names), len(lambda_rest_aa)), np.nan, dtype=np.float32)
    name_to_idx = {str(n): int(i) for i, n in enumerate(names_in.tolist())}
    same_grid = (
        len(lam_in) == len(lambda_rest_aa)
        and np.allclose(np.asarray(lam_in, dtype=np.float32), np.asarray(lambda_rest_aa, dtype=np.float32), rtol=0.0, atol=1e-4)
    )
    matched = 0
    for i, name in enumerate(names.tolist()):
        j = name_to_idx.get(str(name))
        if j is None:
            continue
        row = np.asarray(recon_in[j], dtype=np.float32)
        if same_grid:
            out[i] = row
            matched += 1
            continue
        finite = np.isfinite(lam_in) & np.isfinite(row)
        if int(np.sum(finite)) < 2:
            continue
        out[i] = np.interp(
            np.asarray(lambda_rest_aa, dtype=np.float32),
            np.asarray(lam_in[finite], dtype=np.float32),
            np.asarray(row[finite], dtype=np.float32),
            left=np.nan,
            right=np.nan,
        ).astype(np.float32)
        matched += 1
    return out, matched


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


def _pick_threshold(summary: dict, requested: float) -> float:
    if requested >= 0:
        return float(requested)
    table = summary.get("precision_recall_table", [])
    if not table:
        return 0.5
    candidates = [row for row in table if float(row.get("precision", 0.0)) >= 0.9]
    if not candidates:
        return 0.5
    best = max(candidates, key=lambda row: float(row.get("recall", 0.0)))
    return float(best["threshold"])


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


def _plot_prob_hist(path: Path, prob: np.ndarray, pred_pos: np.ndarray, threshold: float) -> None:
    finite = np.isfinite(prob)
    fig, ax = plt.subplots(1, 1, figsize=(7.8, 4.8))
    ax.hist(prob[finite], bins=60, color="#377eb8", alpha=0.82, edgecolor="none")
    ax.axvline(float(threshold), color="k", ls="--", lw=1.1, alpha=0.8)
    ax.set_xlabel("Predicted DLA probability")
    ax.set_ylabel("Count")
    ax.set_title(f"LATIS probability distribution (Npos={int(np.sum(pred_pos))})")
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _plot_prob_vs_z(path: Path, z_src: np.ndarray, prob: np.ndarray, threshold: float) -> None:
    finite = np.isfinite(z_src) & np.isfinite(prob)
    fig, ax = plt.subplots(1, 1, figsize=(7.8, 4.8))
    ax.scatter(z_src[finite], prob[finite], s=8, alpha=0.55, color="#377eb8")
    ax.axhline(float(threshold), color="k", ls="--", lw=1.1, alpha=0.8)
    ax.set_xlabel("z_src")
    ax.set_ylabel("Predicted DLA probability")
    ax.set_title("LATIS DLA probability vs source redshift")
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _true_spans(mask: np.ndarray, lambda_rest: np.ndarray) -> list[tuple[float, float]]:
    spans: list[tuple[float, float]] = []
    if mask.size == 0:
        return spans
    dx = float(np.nanmedian(np.diff(lambda_rest)))
    i = 0
    while i < mask.size:
        if not bool(mask[i]):
            i += 1
            continue
        j = i
        while (j + 1) < mask.size and bool(mask[j + 1]):
            j += 1
        spans.append((float(lambda_rest[i] - dx / 2.0), float(lambda_rest[j] + dx / 2.0)))
        i = j + 1
    return spans


def _predicted_dla_metal_positions(center_rest_aa: float, lambda_rest_aa: np.ndarray) -> list[tuple[float, str]]:
    if not np.isfinite(center_rest_aa):
        return []
    scale = float(center_rest_aa) / 1215.67
    x0 = float(np.nanmin(lambda_rest_aa))
    x1 = float(np.nanmax(lambda_rest_aa))
    out: list[tuple[float, str]] = []
    for label, lam_abs in DLA_METAL_LINES:
        lam_src_rest = scale * float(lam_abs)
        if x0 <= lam_src_rest <= x1:
            out.append((float(lam_src_rest), str(label)))
    return out


def _plot_one_candidate(
    path: Path,
    *,
    name: str,
    z_src: float,
    lambda_rest: np.ndarray,
    flux: np.ndarray,
    err: np.ndarray,
    continuum: np.ndarray,
    spender_continuum: np.ndarray | None,
    weight: np.ndarray,
    center_pred: float,
    center_true: float | None = None,
    lognhi_pred: float,
    prob: float,
    threshold: float,
    b_kms: float,
) -> None:
    trans = _voigt_transmission_grid(
        lambda_rest_aa=lambda_rest,
        centers_rest_aa=np.asarray([center_pred], dtype=np.float32),
        log_nhi=np.asarray([lognhi_pred], dtype=np.float32),
        b_kms=float(b_kms),
    )[0]
    flux_fit = (continuum * trans).astype(np.float32)
    ok = np.isfinite(lambda_rest) & np.isfinite(flux) & np.isfinite(err) & np.isfinite(continuum) & (err > 0)
    if not np.any(ok):
        return
    has_spender = spender_continuum is not None and np.any(np.isfinite(spender_continuum))
    mask_bad = (~ok) | (weight <= 0)
    spans = _true_spans(mask_bad, lambda_rest)
    resid_mfr = np.full_like(flux, np.nan, dtype=np.float32)
    resid_fit = np.full_like(flux, np.nan, dtype=np.float32)
    good = ok & np.isfinite(flux_fit)
    resid_mfr[good] = ((flux[good] - continuum[good]) / err[good]).astype(np.float32)
    resid_fit[good] = ((flux[good] - flux_fit[good]) / err[good]).astype(np.float32)
    resid_spender = np.full_like(flux, np.nan, dtype=np.float32)
    if has_spender:
        gsp = ok & np.isfinite(spender_continuum)
        resid_spender[gsp] = ((flux[gsp] - spender_continuum[gsp]) / err[gsp]).astype(np.float32)

    fig = plt.figure(figsize=(23.0, 10.5))
    gs = fig.add_gridspec(3, 1, height_ratios=[3.2, 1.2, 1.25], hspace=0.08)
    ax = fig.add_subplot(gs[0, 0])
    ax_res = fig.add_subplot(gs[1, 0], sharex=ax)
    ax_prof = fig.add_subplot(gs[2, 0])

    first = True
    for x0, x1 in spans:
        lbl = "Masked" if first else None
        ax.axvspan(x0, x1, color="0.85", alpha=0.65, linewidth=0, zorder=0, label=lbl)
        ax_res.axvspan(x0, x1, color="0.85", alpha=0.65, linewidth=0, zorder=0)
        first = False

    ax.plot(lambda_rest, flux, color="0.25", lw=1.0, label="Observed")
    ax.fill_between(lambda_rest, flux - err, flux + err, color="0.35", alpha=0.10, linewidth=0, label="±1σ")
    ax.plot(lambda_rest, continuum, color="#377eb8", lw=1.4, alpha=0.95, label="LATIS continuum (model_mfr)")
    if has_spender:
        ax.plot(lambda_rest, spender_continuum, color="#ff7f00", lw=1.2, alpha=0.92, label="Spender reconstruction")
    ax.plot(lambda_rest, flux_fit, color="#e41a1c", lw=1.2, ls="--", label="Best-fit DLA profile")
    ax.axvline(1215.67, color="k", ls=":", lw=1.0, alpha=0.45)
    if np.isfinite(center_pred):
        ax.axvline(float(center_pred), color="#e41a1c", lw=1.2, ls="--", alpha=0.8)
    if center_true is not None and np.isfinite(center_true):
        ax.axvline(float(center_true), color="#4daf4a", lw=1.2, ls=":", alpha=0.9, label="True injected DLA")
    dip = trans < 0.98
    if np.any(dip):
        ax.fill_between(
            lambda_rest,
            np.nanmin(flux[ok]) - 0.25,
            np.nanmax(flux[ok]) + 0.2,
            where=dip,
            color="#e41a1c",
            alpha=0.05,
            linewidth=0,
            zorder=0.5,
        )

    metal_positions = _predicted_dla_metal_positions(float(center_pred), lambda_rest)
    first_metal = True
    for k, (xmet, lab) in enumerate(metal_positions):
        metal_label = "DLA metal lines (fit z_abs)" if first_metal else None
        ax.axvline(xmet, color="#6a3d9a", lw=1.0, ls=":", alpha=0.60, label=metal_label)
        ax_res.axvline(xmet, color="#6a3d9a", lw=1.0, ls=":", alpha=0.55)
        yfrac = 0.98 - 0.055 * (k % 7)
        ax.text(
            float(xmet),
            yfrac,
            str(lab),
            transform=ax.get_xaxis_transform(),
            rotation=90,
            va="top",
            ha="center",
            fontsize=8,
            color="#6a3d9a",
            alpha=0.85,
            clip_on=True,
        )
        first_metal = False

    axr = ax.twinx()
    err_plot = np.where(np.isfinite(err), err, np.nan).astype(np.float32)
    axr.plot(lambda_rest, err_plot, color="#1b9e77", lw=1.15, ls="--", alpha=0.9, label="1σ error")
    axr.set_ylabel("1σ (normalized)")
    good_err = np.isfinite(err_plot) & (err_plot > 0)
    if np.any(good_err):
        ymax = float(np.nanpercentile(err_plot[good_err], 99.0) * 1.2)
        axr.set_ylim(0.0, max(0.1, ymax))

    y_low = float(np.nanpercentile(flux[ok], 0.5) - 0.2)
    y_high = float(np.nanpercentile(flux[ok], 99.5) + 0.2)
    ax.set_ylim(y_low, max(1.5, y_high))
    ax.set_ylabel("Normalized flux")
    ax.set_title(
        f"{name}  z={z_src:.4f}  prob={prob:.3f}  "
        f"logNHI={lognhi_pred:.2f}  ctr={center_pred:.1f}A  thr={threshold:.3f}"
    )
    ax.grid(True, alpha=0.2)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = axr.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8, frameon=False)

    ax_res.axhline(0.0, color="0.5", lw=1.0)
    ax_res.plot(lambda_rest, resid_mfr, color="#377eb8", lw=1.0, alpha=0.95, label=r"(obs-model_mfr)/$\sigma$")
    if has_spender:
        ax_res.plot(lambda_rest, resid_spender, color="#ff7f00", lw=1.0, alpha=0.9, label=r"(obs-spender)/$\sigma$")
    ax_res.plot(lambda_rest, resid_fit, color="#e41a1c", lw=1.0, alpha=0.95, label=r"(obs-DLA fit)/$\sigma$")
    if np.isfinite(center_pred):
        ax_res.axvline(float(center_pred), color="#e41a1c", lw=1.0, ls="--", alpha=0.8)
    if center_true is not None and np.isfinite(center_true):
        ax_res.axvline(float(center_true), color="#4daf4a", lw=1.0, ls=":", alpha=0.9)
    ax_res.set_ylabel(r"Residual [$\sigma$]")
    ax_res.set_ylim(-5.0, 5.0)
    ax_res.grid(True, alpha=0.2)
    ax_res.legend(loc="upper right", fontsize=8, frameon=False)

    local_half_width = 80.0
    if np.isfinite(center_pred):
        x0 = float(center_pred - local_half_width)
        x1 = float(center_pred + local_half_width)
    else:
        x0 = 1100.0
        x1 = 1220.0
    reg = (lambda_rest >= x0) & (lambda_rest <= x1)
    if np.count_nonzero(reg) < 10:
        reg = np.isfinite(lambda_rest)
    t_obs = np.full_like(flux, np.nan, dtype=np.float32)
    t_obs[ok] = (flux[ok] / continuum[ok]).astype(np.float32)
    ax_prof.plot(lambda_rest[reg], t_obs[reg], color="0.25", lw=1.0, label=r"Observed $T=F/C_{\rm mfr}$")
    ax_prof.plot(lambda_rest[reg], trans[reg], color="#e41a1c", lw=1.35, label=r"Best-fit DLA $T_{\rm DLA}$")
    if np.isfinite(center_pred):
        ax_prof.axvline(float(center_pred), color="#e41a1c", lw=1.1, ls="--", alpha=0.8)
    if center_true is not None and np.isfinite(center_true):
        ax_prof.axvline(float(center_true), color="#4daf4a", lw=1.1, ls=":", alpha=0.9)
    ax_prof.axhline(1.0, color="0.4", lw=1.0, ls=":")
    ax_prof.axhline(0.0, color="0.4", lw=1.0, ls=":")
    ax_prof.set_xlim(float(np.nanmin(lambda_rest[reg])), float(np.nanmax(lambda_rest[reg])))
    ax_prof.set_ylim(-0.4, 1.4)
    ax_prof.set_ylabel("Transmission")
    ax_prof.set_xlabel(r"Rest wavelength [$\AA$]")
    ax_prof.grid(True, alpha=0.2)
    ax_prof.legend(loc="lower right", fontsize=8, frameon=False)

    fig.align_ylabels([ax, ax_res, ax_prof])
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _build_window_features_for_center(
    *,
    flux_i: np.ndarray,
    err_i: np.ndarray,
    valid_i: np.ndarray,
    t_i: np.ndarray,
    sigma_t_i: np.ndarray,
    t_sm3_i: np.ndarray,
    t_sm7_i: np.ndarray,
    t_sm15_i: np.ndarray,
    logerr_i: np.ndarray,
    center_idx: int,
    half: int,
    window_size: int,
) -> np.ndarray:
    wlo = int(center_idx - half)
    whi = int(center_idx + half + 1)
    feat = np.zeros((int(window_size), 8), dtype=np.float32)
    vw = valid_i[wlo:whi]
    feat[:, 0] = np.nan_to_num(flux_i[wlo:whi], nan=0.0, posinf=0.0, neginf=0.0)
    feat[:, 1] = np.nan_to_num(logerr_i[wlo:whi], nan=0.0, posinf=0.0, neginf=0.0)
    feat[:, 2] = np.nan_to_num(t_i[wlo:whi], nan=0.0, posinf=0.0, neginf=0.0)
    feat[:, 3] = np.nan_to_num(sigma_t_i[wlo:whi], nan=0.0, posinf=0.0, neginf=0.0)
    feat[:, 4] = vw.astype(np.float32)
    feat[:, 5] = np.nan_to_num(t_sm3_i[wlo:whi], nan=0.0, posinf=0.0, neginf=0.0)
    feat[:, 6] = np.nan_to_num(t_sm7_i[wlo:whi], nan=0.0, posinf=0.0, neginf=0.0)
    feat[:, 7] = np.nan_to_num(t_sm15_i[wlo:whi], nan=0.0, posinf=0.0, neginf=0.0)
    return feat


def _weighted_corr(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    good = np.isfinite(x) & np.isfinite(y) & np.isfinite(w) & (w > 0)
    if int(np.sum(good)) < 5:
        return float("nan")
    xx = np.asarray(x[good], dtype=np.float64)
    yy = np.asarray(y[good], dtype=np.float64)
    ww = np.asarray(w[good], dtype=np.float64)
    wsum = float(np.sum(ww))
    if wsum <= 0:
        return float("nan")
    mx = float(np.sum(ww * xx) / wsum)
    my = float(np.sum(ww * yy) / wsum)
    dx = xx - mx
    dy = yy - my
    vx = float(np.sum(ww * dx * dx))
    vy = float(np.sum(ww * dy * dy))
    if (vx <= 0) or (vy <= 0):
        return float("nan")
    cov = float(np.sum(ww * dx * dy))
    return float(cov / np.sqrt(vx * vy))


def _candidate_quality_from_trans(
    *,
    lambda_rest_aa: np.ndarray,
    flux_i: np.ndarray,
    err_i: np.ndarray,
    cont_i: np.ndarray,
    weight_i: np.ndarray,
    center_rest_aa: float,
    trans_model: np.ndarray,
    window_half_aa: float,
    min_dchi2: float,
    min_corr: float,
    min_ew_aa: float,
    min_ew_model_frac: float,
) -> tuple[bool, float, float, float, float]:
    if not np.isfinite(center_rest_aa):
        return False, float("nan"), float("nan"), float("nan"), float("nan")
    local = np.abs(lambda_rest_aa - float(center_rest_aa)) <= float(window_half_aa)
    ok = (
        local
        & np.isfinite(lambda_rest_aa)
        & np.isfinite(flux_i)
        & np.isfinite(err_i)
        & np.isfinite(cont_i)
        & np.isfinite(trans_model)
        & (err_i > 0)
        & (np.abs(cont_i) > 0)
        & (weight_i > 0)
    )
    if int(np.sum(ok)) < 15:
        return False, float("nan"), float("nan"), float("nan"), float("nan")

    t_obs = np.asarray(flux_i[ok] / cont_i[ok], dtype=np.float64)
    sigma_t = np.asarray(err_i[ok] / np.abs(cont_i[ok]), dtype=np.float64)
    t_mod = np.asarray(trans_model[ok], dtype=np.float64)
    x = np.asarray(lambda_rest_aa[ok], dtype=np.float64)
    if x.size < 2:
        return False, float("nan"), float("nan"), float("nan"), float("nan")

    good = np.isfinite(t_obs) & np.isfinite(sigma_t) & np.isfinite(t_mod) & (sigma_t > 0)
    if int(np.sum(good)) < 15:
        return False, float("nan"), float("nan"), float("nan"), float("nan")
    t_obs = t_obs[good]
    sigma_t = sigma_t[good]
    t_mod = t_mod[good]
    x = x[good]

    chi2_no = float(np.sum(np.square((t_obs - 1.0) / sigma_t)))
    chi2_mod = float(np.sum(np.square((t_obs - t_mod) / sigma_t)))
    dchi2 = float(chi2_no - chi2_mod)

    dl = float(np.nanmedian(np.diff(x)))
    dl = dl if np.isfinite(dl) and (dl > 0) else 1.0
    ew_obs = float(np.sum(np.clip(1.0 - t_obs, 0.0, 3.0)) * dl)
    ew_mod = float(np.sum(np.clip(1.0 - t_mod, 0.0, 3.0)) * dl)

    obs_def = np.clip(1.0 - t_obs, -1.0, 3.0)
    mod_def = np.clip(1.0 - t_mod, 0.0, 3.0)
    w = 1.0 / np.square(sigma_t)
    corr = _weighted_corr(obs_def, mod_def, w)

    passes = (
        np.isfinite(dchi2)
        and np.isfinite(corr)
        and np.isfinite(ew_obs)
        and np.isfinite(ew_mod)
        and (dchi2 >= float(min_dchi2))
        and (corr >= float(min_corr))
        and (ew_obs >= float(min_ew_aa))
        and (ew_obs >= float(min_ew_model_frac) * ew_mod)
    )
    return bool(passes), float(dchi2), float(corr), float(ew_obs), float(ew_mod)


def _refine_center_lognhi_local(
    *,
    lambda_rest_aa: np.ndarray,
    t_obs: np.ndarray,
    sigma_t: np.ndarray,
    valid_i: np.ndarray,
    weight_i: np.ndarray,
    center_init_aa: float,
    lognhi_init: float,
    b_kms: float,
    center_half_aa: float,
    center_step_aa: float,
    window_half_aa: float,
    lognhi_half: float,
    lognhi_step: float,
    min_points: int = 12,
) -> tuple[float, float]:
    if (not np.isfinite(center_init_aa)) or (not np.isfinite(lognhi_init)):
        return float(center_init_aa), float(lognhi_init)
    base = (
        np.isfinite(lambda_rest_aa)
        & np.isfinite(t_obs)
        & np.isfinite(sigma_t)
        & (sigma_t > 0)
        & valid_i
        & (weight_i > 0)
    )
    if int(np.sum(base)) < int(min_points):
        return float(center_init_aa), float(lognhi_init)

    def _chi2_for(center_aa: float, lognhi: float) -> float:
        local = base & (np.abs(lambda_rest_aa - float(center_aa)) <= float(window_half_aa))
        if int(np.sum(local)) < int(min_points):
            return float("inf")
        trans = _voigt_transmission_grid(
            lambda_rest_aa=lambda_rest_aa,
            centers_rest_aa=np.asarray([center_aa], dtype=np.float32),
            log_nhi=np.asarray([lognhi], dtype=np.float32),
            b_kms=float(b_kms),
        )[0]
        resid = (t_obs[local] - trans[local]) / sigma_t[local]
        return float(np.sum(np.square(resid)))

    c_step = max(float(center_step_aa), 0.05)
    c_half = max(float(center_half_aa), 0.0)
    n_c = int(np.floor(c_half / c_step))
    centers = float(center_init_aa) + c_step * np.arange(-n_c, n_c + 1, dtype=np.float32)
    lam_min = float(np.nanmin(lambda_rest_aa[base]))
    lam_max = float(np.nanmax(lambda_rest_aa[base]))
    centers = centers[(centers >= lam_min) & (centers <= lam_max)]
    best_center = float(center_init_aa)
    best_lognhi = float(np.clip(lognhi_init, 18.0, 23.0))
    best_chi2 = _chi2_for(best_center, best_lognhi)
    for c in centers.tolist():
        chi2 = _chi2_for(float(c), best_lognhi)
        if chi2 < best_chi2:
            best_chi2 = chi2
            best_center = float(c)

    n_step = max(float(lognhi_step), 0.02)
    n_half = max(float(lognhi_half), 0.0)
    n_n = int(np.floor(n_half / n_step))
    nhis = best_lognhi + n_step * np.arange(-n_n, n_n + 1, dtype=np.float32)
    nhis = np.clip(nhis, 18.0, 23.0)
    for n in nhis.tolist():
        chi2 = _chi2_for(best_center, float(n))
        if chi2 < best_chi2:
            best_chi2 = chi2
            best_lognhi = float(n)

    for c in centers.tolist():
        chi2 = _chi2_for(float(c), best_lognhi)
        if chi2 < best_chi2:
            best_chi2 = chi2
            best_center = float(c)

    return float(best_center), float(best_lognhi)


def main() -> int:
    parser = argparse.ArgumentParser(description="Apply trained window DLA classifier to LATIS LBG spectra.")
    parser.add_argument("--datadir", type=Path, default=Path("latis_v1.0"))
    parser.add_argument("--qso-exclude-file", type=Path, default=Path("QSO.txt"))
    parser.add_argument("--model-params-npy", type=Path, required=True)
    parser.add_argument("--model-summary-json", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, default=Path("recovery/plots/latis_model_mfr_forestbuf"))
    parser.add_argument("--window-size", type=int, default=257)
    parser.add_argument("--forest-rest-min-aa", type=float, default=1040.0)
    parser.add_argument("--forest-rest-max-aa", type=float, default=1200.0)
    parser.add_argument(
        "--lya-peak-buffer-aa",
        type=float,
        default=30.0,
        help="Exclude DLA fit centers within this rest-frame distance below Ly-alpha (1215.67A).",
    )
    parser.add_argument("--threshold", type=float, default=-1.0)
    parser.add_argument("--fit-edge-buffer-aa", type=float, default=10.0)
    parser.add_argument("--min-valid-frac", type=float, default=0.8)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--scan-stride-pix", type=int, default=2, help="Pixel stride for dense center scanning.")
    parser.add_argument(
        "--nms-separation-aa",
        type=float,
        default=12.0,
        help="Minimum rest-frame separation between retained detections in per-spectrum NMS.",
    )
    parser.add_argument("--disable-quality-filter", action="store_true", help="Disable post-fit quality veto.")
    parser.add_argument("--quality-window-half-aa", type=float, default=35.0)
    parser.add_argument("--quality-min-dchi2", type=float, default=10.0)
    parser.add_argument("--quality-min-corr", type=float, default=0.12)
    parser.add_argument("--quality-min-ew-aa", type=float, default=0.8)
    parser.add_argument("--quality-min-ew-model-frac", type=float, default=0.35)
    parser.add_argument("--disable-fit-refine", action="store_true")
    parser.add_argument("--refine-center-half-aa", type=float, default=20.0)
    parser.add_argument("--refine-center-step-aa", type=float, default=1.0)
    parser.add_argument("--refine-window-half-aa", type=float, default=35.0)
    parser.add_argument("--refine-lognhi-half", type=float, default=0.6)
    parser.add_argument("--refine-lognhi-step", type=float, default=0.1)
    parser.add_argument("--b-kms", type=float, default=30.0)
    parser.add_argument(
        "--spender-recon-npz",
        type=Path,
        default=Path("examples/lbg_6/final_reconstructions/reconstructions.npz"),
        help="Optional Spender reconstruction file (recon_flux_norm) for residual overlays.",
    )
    parser.add_argument("--topn", type=int, default=300)
    parser.add_argument("--plot-n", type=int, default=500)
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    qso_path = _resolve_qso_path(Path(args.qso_exclude_file))

    dataset = load_latis_lbg_restframe(
        datadir=Path(args.datadir),
        qso_exclude_file=qso_path,
        max_spectra=None,
        seed=0,
    )
    names = np.asarray(dataset.names, dtype=object)
    z_src = np.asarray(dataset.z, dtype=np.float32)
    lam = np.asarray(dataset.lambda_rest_aa, dtype=np.float32)
    flux = np.asarray(dataset.flux, dtype=np.float32)
    err = np.asarray(dataset.err, dtype=np.float32)
    cont = np.asarray(dataset.model_mfr, dtype=np.float32)
    weight = np.asarray(dataset.weight, dtype=np.float32)
    spender_cont, n_spender_match = _load_spender_reconstruction(
        args.spender_recon_npz,
        names=names,
        lambda_rest_aa=lam,
    )

    n_spec, n_lam = flux.shape
    half = int(args.window_size) // 2
    if int(args.window_size) % 2 != 1:
        raise ValueError("--window-size must be odd.")

    with Path(args.model_summary_json).open("r", encoding="utf-8") as file_handle:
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

    valid = np.isfinite(flux) & np.isfinite(err) & np.isfinite(cont) & (err > 0) & (np.abs(cont) > 0) & (weight > 0)
    valid_lam_min = np.full((n_spec,), np.nan, dtype=np.float32)
    valid_lam_max = np.full((n_spec,), np.nan, dtype=np.float32)
    for i in range(n_spec):
        ok = valid[i]
        if not np.any(ok):
            continue
        lam_i = lam[ok]
        valid_lam_min[i] = np.nanmin(lam_i)
        valid_lam_max[i] = np.nanmax(lam_i)

    t = np.full_like(flux, np.nan, dtype=np.float32)
    sigma_t = np.full_like(err, np.nan, dtype=np.float32)
    t[valid] = (flux[valid] / cont[valid]).astype(np.float32)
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
    lya_center_max = float(1215.67 - float(args.lya_peak_buffer_aa))

    centers_seed = np.full((n_spec,), -1, dtype=np.int32)
    valid_spec = np.zeros((n_spec,), dtype=bool)
    prob = np.full((n_spec,), np.nan, dtype=np.float32)
    off_pred = np.full((n_spec,), np.nan, dtype=np.float32)
    nhi_pred = np.full((n_spec,), np.nan, dtype=np.float32)
    center_pred_idx = np.full((n_spec,), np.nan, dtype=np.float32)
    center_pred = np.full((n_spec,), np.nan, dtype=np.float32)
    pred_pos = np.zeros((n_spec,), dtype=bool)
    n_detections = np.zeros((n_spec,), dtype=np.int32)
    quality_pass = np.zeros((n_spec,), dtype=bool)
    quality_dchi2 = np.full((n_spec,), np.nan, dtype=np.float32)
    quality_corr = np.full((n_spec,), np.nan, dtype=np.float32)
    quality_ew_obs = np.full((n_spec,), np.nan, dtype=np.float32)
    quality_ew_model = np.full((n_spec,), np.nan, dtype=np.float32)

    model = WindowCnn()

    @jax.jit
    def _forward(batch: jnp.ndarray):
        cls_logit, off_scaled, nhi_scaled = model.apply({"params": params}, batch)
        prob_batch = jax.nn.sigmoid(cls_logit)
        return prob_batch, off_scaled, nhi_scaled

    stride = max(1, int(args.scan_stride_pix))
    nms_sep = float(args.nms_separation_aa)
    pix_idx = np.arange(n_lam, dtype=np.float32)
    for i in range(n_spec):
        cand = forest_idx.copy()
        cand = cand[::stride]
        cand = cand[lam[cand] <= lya_center_max]
        lo = float(valid_lam_min[i]) + float(args.fit_edge_buffer_aa) if np.isfinite(valid_lam_min[i]) else np.inf
        hi = float(valid_lam_max[i]) - float(args.fit_edge_buffer_aa) if np.isfinite(valid_lam_max[i]) else -np.inf
        cand = cand[(lam[cand] >= lo) & (lam[cand] <= hi)]
        if cand.size == 0:
            continue

        keep_centers: list[int] = []
        for ci in cand.tolist():
            wlo = int(ci - half)
            whi = int(ci + half + 1)
            vw = valid[i, wlo:whi]
            if float(np.mean(vw.astype(np.float32))) >= float(args.min_valid_frac):
                keep_centers.append(int(ci))
        if len(keep_centers) == 0:
            continue

        centers_arr = np.asarray(keep_centers, dtype=np.int32)
        feats = np.zeros((len(keep_centers), int(args.window_size), 8), dtype=np.float32)
        for k, ci in enumerate(keep_centers):
            feats[k] = _build_window_features_for_center(
                flux_i=flux[i],
                err_i=err[i],
                valid_i=valid[i],
                t_i=t[i],
                sigma_t_i=sigma_t[i],
                t_sm3_i=t_sm3[i],
                t_sm7_i=t_sm7[i],
                t_sm15_i=t_sm15[i],
                logerr_i=logerr[i],
                center_idx=int(ci),
                half=half,
                window_size=int(args.window_size),
            )

        p_all = np.full((len(keep_centers),), np.nan, dtype=np.float32)
        o_all = np.full((len(keep_centers),), np.nan, dtype=np.float32)
        n_all = np.full((len(keep_centers),), np.nan, dtype=np.float32)
        for k0 in range(0, len(keep_centers), int(args.batch_size)):
            sl = slice(k0, min(len(keep_centers), k0 + int(args.batch_size)))
            batch = jnp.asarray(feats[sl], dtype=jnp.float32)
            pb, ob, nb = _forward(batch)
            p_all[sl] = np.asarray(pb, dtype=np.float32)
            o_all[sl] = np.asarray(ob, dtype=np.float32) * off_std + off_mean
            n_all[sl] = np.asarray(nb, dtype=np.float32) * nhi_std + nhi_mean

        center_idx_all = np.clip(centers_arr.astype(np.float32) + np.nan_to_num(o_all, nan=0.0), 0.0, float(n_lam - 1))
        center_all = np.interp(center_idx_all, pix_idx, lam).astype(np.float32)
        n_all = np.clip(n_all, 18.0, 23.0)
        in_range = (
            np.isfinite(center_all)
            & np.isfinite(p_all)
            & np.isfinite(n_all)
            & (center_all >= lo)
            & (center_all <= hi)
            & (center_all <= float(lya_center_max))
        )
        if not np.any(in_range):
            continue
        valid_spec[i] = True
        idx = np.where(in_range)[0]
        order_i = idx[np.argsort(np.nan_to_num(p_all[idx], nan=-np.inf))[::-1]]
        if order_i.size == 0:
            continue

        best = int(order_i[0])
        centers_seed[i] = int(centers_arr[best])
        prob[i] = float(p_all[best])
        off_pred[i] = float(o_all[best])
        nhi_pred[i] = float(n_all[best])
        center_pred_idx[i] = float(center_idx_all[best])
        center_pred[i] = float(center_all[best])

        strong_all = [int(k) for k in order_i.tolist() if float(p_all[k]) >= float(threshold)]
        quality_map: dict[int, tuple[bool, float, float, float, float]] = {}
        strong = list(strong_all)
        if strong_all and (not bool(args.disable_quality_filter)):
            trans_all = _voigt_transmission_grid(
                lambda_rest_aa=lam,
                centers_rest_aa=center_all[np.asarray(strong_all, dtype=np.int32)],
                log_nhi=n_all[np.asarray(strong_all, dtype=np.int32)],
                b_kms=float(args.b_kms),
            )
            strong = []
            for ik, k in enumerate(strong_all):
                q_pass, q_dchi2, q_corr, q_ew_obs, q_ew_mod = _candidate_quality_from_trans(
                    lambda_rest_aa=lam,
                    flux_i=flux[i],
                    err_i=err[i],
                    cont_i=cont[i],
                    weight_i=weight[i],
                    center_rest_aa=float(center_all[k]),
                    trans_model=trans_all[ik],
                    window_half_aa=float(args.quality_window_half_aa),
                    min_dchi2=float(args.quality_min_dchi2),
                    min_corr=float(args.quality_min_corr),
                    min_ew_aa=float(args.quality_min_ew_aa),
                    min_ew_model_frac=float(args.quality_min_ew_model_frac),
                )
                quality_map[int(k)] = (q_pass, q_dchi2, q_corr, q_ew_obs, q_ew_mod)
                if q_pass:
                    strong.append(int(k))

        kept: list[int] = []
        for k in strong:
            ck = float(center_all[k])
            if not kept:
                kept.append(int(k))
                continue
            if all(abs(ck - float(center_all[j])) >= nms_sep for j in kept):
                kept.append(int(k))
        n_detections[i] = int(len(kept))
        if kept:
            k0 = int(kept[0])
            center_sel = float(center_all[k0])
            nhi_sel = float(n_all[k0])
            if not bool(args.disable_fit_refine):
                center_sel, nhi_sel = _refine_center_lognhi_local(
                    lambda_rest_aa=lam,
                    t_obs=t[i],
                    sigma_t=sigma_t[i],
                    valid_i=valid[i],
                    weight_i=weight[i],
                    center_init_aa=float(center_sel),
                    lognhi_init=float(nhi_sel),
                    b_kms=float(args.b_kms),
                    center_half_aa=float(args.refine_center_half_aa),
                    center_step_aa=float(args.refine_center_step_aa),
                    window_half_aa=float(args.refine_window_half_aa),
                    lognhi_half=float(args.refine_lognhi_half),
                    lognhi_step=float(args.refine_lognhi_step),
                )
            pred_pos[i] = True
            centers_seed[i] = int(centers_arr[k0])
            prob[i] = float(p_all[k0])
            off_pred[i] = float(o_all[k0])
            nhi_pred[i] = float(nhi_sel)
            center_pred[i] = float(center_sel)
            center_pred_idx[i] = float(np.interp(center_sel, lam, pix_idx))
            quality_pass[i] = True
            trans_sel = _voigt_transmission_grid(
                lambda_rest_aa=lam,
                centers_rest_aa=np.asarray([float(center_sel)], dtype=np.float32),
                log_nhi=np.asarray([float(nhi_sel)], dtype=np.float32),
                b_kms=float(args.b_kms),
            )[0]
            q_pass, q_dchi2, q_corr, q_ew_obs, q_ew_mod = _candidate_quality_from_trans(
                lambda_rest_aa=lam,
                flux_i=flux[i],
                err_i=err[i],
                cont_i=cont[i],
                weight_i=weight[i],
                center_rest_aa=float(center_sel),
                trans_model=trans_sel,
                window_half_aa=float(args.quality_window_half_aa),
                min_dchi2=float(args.quality_min_dchi2),
                min_corr=float(args.quality_min_corr),
                min_ew_aa=float(args.quality_min_ew_aa),
                min_ew_model_frac=float(args.quality_min_ew_model_frac),
            )
            quality_pass[i] = bool(q_pass)
            quality_dchi2[i] = float(q_dchi2)
            quality_corr[i] = float(q_corr)
            quality_ew_obs[i] = float(q_ew_obs)
            quality_ew_model[i] = float(q_ew_mod)
        elif strong_all and (not bool(args.disable_quality_filter)):
            k0 = int(strong_all[0])
            if k0 in quality_map:
                quality_dchi2[i] = float(quality_map[k0][1])
                quality_corr[i] = float(quality_map[k0][2])
                quality_ew_obs[i] = float(quality_map[k0][3])
                quality_ew_model[i] = float(quality_map[k0][4])

    pred_in_range = (
        np.isfinite(center_pred)
        & np.isfinite(valid_lam_min)
        & np.isfinite(valid_lam_max)
        & (center_pred >= (valid_lam_min + float(args.fit_edge_buffer_aa)))
        & (center_pred <= (valid_lam_max - float(args.fit_edge_buffer_aa)))
        & (center_pred <= float(lya_center_max))
    )
    pred_pos = pred_pos & valid_spec & pred_in_range & np.isfinite(prob) & np.isfinite(nhi_pred)
    if not bool(args.disable_quality_filter):
        pred_pos = pred_pos & quality_pass

    z_abs_pred = np.full((n_spec,), np.nan, dtype=np.float32)
    good_pos = pred_pos & np.isfinite(center_pred) & np.isfinite(z_src)
    z_abs_pred[good_pos] = (center_pred[good_pos] * (1.0 + z_src[good_pos]) / 1215.67 - 1.0).astype(np.float32)

    order = np.argsort(np.nan_to_num(prob, nan=-np.inf))[::-1]
    topn = int(min(max(args.topn, 0), len(order)))
    plot_n = int(min(max(args.plot_n, 0), int(np.sum(pred_pos))))

    out_all = outdir / "latis_classifier_all_metrics.csv"
    fieldnames = [
        "rank",
        "irow",
        "name",
        "z_src",
        "probability",
        "predicted_positive",
        "predicted_lognhi",
        "predicted_center_rest_aa",
        "predicted_z_abs",
        "predicted_offset_pix",
        "n_detections_above_threshold",
        "quality_pass",
        "quality_dchi2",
        "quality_corr",
        "quality_ew_obs_aa",
        "quality_ew_model_aa",
        "seed_center_idx",
        "seed_center_rest_aa",
        "valid_for_inference",
        "pred_center_in_range",
        "valid_lam_min",
        "valid_lam_max",
    ]
    with out_all.open("w", newline="", encoding="utf-8") as file_handle:
        writer = csv.DictWriter(file_handle, fieldnames=fieldnames)
        writer.writeheader()
        for rank, i in enumerate(order.tolist(), start=1):
            seed_i = int(centers_seed[i])
            seed_rest = float(lam[seed_i]) if seed_i >= 0 else float("nan")
            writer.writerow(
                {
                    "rank": int(rank),
                    "irow": int(i),
                    "name": str(names[i]),
                    "z_src": float(z_src[i]),
                    "probability": float(prob[i]) if np.isfinite(prob[i]) else float("nan"),
                    "predicted_positive": int(bool(pred_pos[i])),
                    "predicted_lognhi": float(nhi_pred[i]) if np.isfinite(nhi_pred[i]) else float("nan"),
                    "predicted_center_rest_aa": float(center_pred[i]) if np.isfinite(center_pred[i]) else float("nan"),
                    "predicted_z_abs": float(z_abs_pred[i]) if np.isfinite(z_abs_pred[i]) else float("nan"),
                    "predicted_offset_pix": float(off_pred[i]) if np.isfinite(off_pred[i]) else float("nan"),
                    "n_detections_above_threshold": int(n_detections[i]),
                    "quality_pass": int(bool(quality_pass[i])),
                    "quality_dchi2": float(quality_dchi2[i]) if np.isfinite(quality_dchi2[i]) else float("nan"),
                    "quality_corr": float(quality_corr[i]) if np.isfinite(quality_corr[i]) else float("nan"),
                    "quality_ew_obs_aa": float(quality_ew_obs[i]) if np.isfinite(quality_ew_obs[i]) else float("nan"),
                    "quality_ew_model_aa": float(quality_ew_model[i]) if np.isfinite(quality_ew_model[i]) else float("nan"),
                    "seed_center_idx": int(seed_i),
                    "seed_center_rest_aa": seed_rest,
                    "valid_for_inference": int(bool(valid_spec[i])),
                    "pred_center_in_range": int(bool(pred_in_range[i])),
                    "valid_lam_min": float(valid_lam_min[i]) if np.isfinite(valid_lam_min[i]) else float("nan"),
                    "valid_lam_max": float(valid_lam_max[i]) if np.isfinite(valid_lam_max[i]) else float("nan"),
                }
            )

    pos_order = [int(i) for i in order.tolist() if bool(pred_pos[i])]
    out_cand = outdir / "latis_classifier_candidates.csv"
    with out_cand.open("w", newline="", encoding="utf-8") as file_handle:
        writer = csv.DictWriter(file_handle, fieldnames=fieldnames)
        writer.writeheader()
        for rank, i in enumerate(pos_order[:topn], start=1):
            seed_i = int(centers_seed[i])
            seed_rest = float(lam[seed_i]) if seed_i >= 0 else float("nan")
            writer.writerow(
                {
                    "rank": int(rank),
                    "irow": int(i),
                    "name": str(names[i]),
                    "z_src": float(z_src[i]),
                    "probability": float(prob[i]),
                    "predicted_positive": 1,
                    "predicted_lognhi": float(nhi_pred[i]),
                    "predicted_center_rest_aa": float(center_pred[i]),
                    "predicted_z_abs": float(z_abs_pred[i]) if np.isfinite(z_abs_pred[i]) else float("nan"),
                    "predicted_offset_pix": float(off_pred[i]) if np.isfinite(off_pred[i]) else float("nan"),
                    "n_detections_above_threshold": int(n_detections[i]),
                    "quality_pass": int(bool(quality_pass[i])),
                    "quality_dchi2": float(quality_dchi2[i]) if np.isfinite(quality_dchi2[i]) else float("nan"),
                    "quality_corr": float(quality_corr[i]) if np.isfinite(quality_corr[i]) else float("nan"),
                    "quality_ew_obs_aa": float(quality_ew_obs[i]) if np.isfinite(quality_ew_obs[i]) else float("nan"),
                    "quality_ew_model_aa": float(quality_ew_model[i]) if np.isfinite(quality_ew_model[i]) else float("nan"),
                    "seed_center_idx": int(seed_i),
                    "seed_center_rest_aa": seed_rest,
                    "valid_for_inference": int(bool(valid_spec[i])),
                    "pred_center_in_range": int(bool(pred_in_range[i])),
                    "valid_lam_min": float(valid_lam_min[i]) if np.isfinite(valid_lam_min[i]) else float("nan"),
                    "valid_lam_max": float(valid_lam_max[i]) if np.isfinite(valid_lam_max[i]) else float("nan"),
                }
            )

    out_hist = outdir / "latis_classifier_probability_hist.png"
    out_scatter = outdir / "latis_classifier_probability_vs_z.png"
    _plot_prob_hist(out_hist, prob[valid_spec], pred_pos, threshold)
    _plot_prob_vs_z(out_scatter, z_src[valid_spec], prob[valid_spec], threshold)

    plot_dir = outdir / "latis_classifier_top_plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    for i in pos_order[:plot_n]:
        score = float(prob[i])
        out_path = plot_dir / f"dla_{str(names[i])}_z{float(z_src[i]):.4f}_p{score:.3f}.png"
        _plot_one_candidate(
            out_path,
            name=str(names[i]),
            z_src=float(z_src[i]),
            lambda_rest=lam,
            flux=flux[i],
            err=err[i],
            continuum=cont[i],
            spender_continuum=(spender_cont[i] if spender_cont is not None else None),
            weight=weight[i],
            center_pred=float(center_pred[i]),
            lognhi_pred=float(nhi_pred[i]),
            prob=float(prob[i]),
            threshold=float(threshold),
            b_kms=float(args.b_kms),
        )

    out_npz = outdir / "latis_classifier_inference.npz"
    np.savez_compressed(
        out_npz,
        names=names.astype(object),
        z_src=z_src.astype(np.float32),
        probability=prob.astype(np.float32),
        predicted_positive=pred_pos.astype(np.int8),
        predicted_lognhi=nhi_pred.astype(np.float32),
        predicted_center_rest_aa=center_pred.astype(np.float32),
        predicted_z_abs=z_abs_pred.astype(np.float32),
        predicted_offset_pix=off_pred.astype(np.float32),
        n_detections_above_threshold=n_detections.astype(np.int32),
        quality_pass=quality_pass.astype(np.int8),
        quality_dchi2=quality_dchi2.astype(np.float32),
        quality_corr=quality_corr.astype(np.float32),
        quality_ew_obs_aa=quality_ew_obs.astype(np.float32),
        quality_ew_model_aa=quality_ew_model.astype(np.float32),
        center_seed_idx=centers_seed.astype(np.int32),
        valid_for_inference=valid_spec.astype(np.int8),
        pred_center_in_range=pred_in_range.astype(np.int8),
        valid_lam_min=valid_lam_min.astype(np.float32),
        valid_lam_max=valid_lam_max.astype(np.float32),
        threshold=np.float32(threshold),
    )

    finite_prob = np.isfinite(prob) & valid_spec
    summary = {
        "threshold": float(threshold),
        "fit_edge_buffer_aa": float(args.fit_edge_buffer_aa),
        "n_lbg_total": int(n_spec),
        "n_valid_for_inference": int(np.sum(valid_spec)),
        "n_prob_above_threshold": int(np.sum(valid_spec & np.isfinite(prob) & (prob >= float(threshold)))),
        "n_quality_pass_above_threshold": int(np.sum(valid_spec & np.isfinite(prob) & (prob >= float(threshold)) & quality_pass)),
        "n_predicted_positive": int(np.sum(pred_pos)),
        "probability_percentiles_valid": {
            "p50": float(jnp.nanpercentile(jnp.asarray(prob[finite_prob]), 50.0)) if np.any(finite_prob) else float("nan"),
            "p90": float(jnp.nanpercentile(jnp.asarray(prob[finite_prob]), 90.0)) if np.any(finite_prob) else float("nan"),
            "p99": float(jnp.nanpercentile(jnp.asarray(prob[finite_prob]), 99.0)) if np.any(finite_prob) else float("nan"),
        },
        "config": {
            "datadir": str(args.datadir),
            "qso_exclude_file": str(qso_path) if qso_path is not None else None,
            "forest_rest_min_aa": float(args.forest_rest_min_aa),
            "forest_rest_max_aa": float(args.forest_rest_max_aa),
            "lya_peak_buffer_aa": float(args.lya_peak_buffer_aa),
            "window_size": int(args.window_size),
            "min_valid_frac": float(args.min_valid_frac),
            "batch_size": int(args.batch_size),
            "scan_stride_pix": int(args.scan_stride_pix),
            "nms_separation_aa": float(args.nms_separation_aa),
            "disable_quality_filter": bool(args.disable_quality_filter),
            "quality_window_half_aa": float(args.quality_window_half_aa),
            "quality_min_dchi2": float(args.quality_min_dchi2),
            "quality_min_corr": float(args.quality_min_corr),
            "quality_min_ew_aa": float(args.quality_min_ew_aa),
            "quality_min_ew_model_frac": float(args.quality_min_ew_model_frac),
            "disable_fit_refine": bool(args.disable_fit_refine),
            "refine_center_half_aa": float(args.refine_center_half_aa),
            "refine_center_step_aa": float(args.refine_center_step_aa),
            "refine_window_half_aa": float(args.refine_window_half_aa),
            "refine_lognhi_half": float(args.refine_lognhi_half),
            "refine_lognhi_step": float(args.refine_lognhi_step),
            "b_kms": float(args.b_kms),
            "spender_recon_npz": str(args.spender_recon_npz),
            "n_spender_name_matches": int(n_spender_match),
        },
        "outputs": {
            "all_metrics_csv": str(out_all),
            "candidates_csv": str(out_cand),
            "probability_hist_png": str(out_hist),
            "probability_vs_z_png": str(out_scatter),
            "top_plots_dir": str(plot_dir),
            "inference_npz": str(out_npz),
        },
    }
    out_summary = outdir / "latis_classifier_summary.json"
    out_summary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"Wrote: {out_all}")
    print(f"Wrote: {out_cand}")
    print(f"Wrote: {out_hist}")
    print(f"Wrote: {out_scatter}")
    print(f"Wrote: {plot_dir} (top {plot_n} plots)")
    print(f"Wrote: {out_npz}")
    print(f"Wrote: {out_summary}")
    if pos_order:
        best = pos_order[0]
        print(
            f"Top LATIS candidate: {str(names[best])} z_src={float(z_src[best]):.4f} "
            f"p={float(prob[best]):.3f} logNHI={float(nhi_pred[best]):.2f} "
            f"center={float(center_pred[best]):.1f}A z_abs={float(z_abs_pred[best]):.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
