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


def _resolve_qso_path(path: Path) -> Path | None:
    if path.exists():
        return path
    if path.name == "QSO.txt":
        alt = path.with_name("QSO")
        if alt.exists():
            return alt
    return None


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


def _dxdz(z: jnp.ndarray, omega_m: float, omega_lambda: float) -> jnp.ndarray:
    ez = jnp.sqrt(float(omega_m) * jnp.power(1.0 + z, 3.0) + float(omega_lambda))
    return jnp.power(1.0 + z, 2.0) / ez


def _delta_x_one(z0: float, z1: float, *, omega_m: float, omega_lambda: float, n_grid: int = 256) -> float:
    if (not np.isfinite(z0)) or (not np.isfinite(z1)) or (z1 <= z0):
        return 0.0
    z = jnp.linspace(float(z0), float(z1), int(n_grid), dtype=jnp.float32)
    integrand = _dxdz(z, omega_m=float(omega_m), omega_lambda=float(omega_lambda))
    return float(jnp.trapezoid(integrand, z))


def _compute_sightline_z_bounds(
    *,
    z_src: np.ndarray,
    valid_lam_min: np.ndarray,
    valid_lam_max: np.ndarray,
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
        hi = min(float(forest_rest_max_aa), float(valid_lam_max[i]) - float(fit_edge_buffer_aa), float(lya_center_max))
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


def _run_inference(
    *,
    flux: np.ndarray,
    err: np.ndarray,
    cont: np.ndarray,
    weight: np.ndarray,
    z_src: np.ndarray,
    lam: np.ndarray,
    params: dict,
    off_mean: float,
    off_std: float,
    nhi_mean: float,
    nhi_std: float,
    b_kms: float,
    threshold: float,
    window_size: int,
    forest_rest_min_aa: float,
    forest_rest_max_aa: float,
    fit_edge_buffer_aa: float,
    lya_peak_buffer_aa: float,
    min_valid_frac: float,
    scan_stride_pix: int,
    nms_separation_aa: float,
    disable_quality_filter: bool,
    quality_window_half_aa: float,
    quality_min_dchi2: float,
    quality_min_corr: float,
    quality_min_ew_aa: float,
    quality_min_ew_model_frac: float,
    disable_fit_refine: bool,
    refine_center_half_aa: float,
    refine_center_step_aa: float,
    refine_window_half_aa: float,
    refine_lognhi_half: float,
    refine_lognhi_step: float,
    batch_size: int,
) -> dict[str, np.ndarray]:
    n_spec, n_lam = flux.shape
    half = int(window_size) // 2
    if int(window_size) % 2 != 1:
        raise ValueError("--window-size must be odd.")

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

    forest = (lam >= float(forest_rest_min_aa)) & (lam <= float(forest_rest_max_aa))
    forest_idx = np.where(forest)[0]
    forest_idx = forest_idx[(forest_idx >= half) & (forest_idx < (n_lam - half))]
    lya_center_max = float(1215.67 - float(lya_peak_buffer_aa))

    centers_seed = np.full((n_spec,), -1, dtype=np.int32)
    valid_spec = np.zeros((n_spec,), dtype=bool)
    prob = np.full((n_spec,), np.nan, dtype=np.float32)
    off_pred = np.full((n_spec,), np.nan, dtype=np.float32)
    nhi_pred = np.full((n_spec,), np.nan, dtype=np.float32)
    center_pred_idx = np.full((n_spec,), np.nan, dtype=np.float32)
    center_pred = np.full((n_spec,), np.nan, dtype=np.float32)
    pred_pos = np.zeros((n_spec,), dtype=bool)
    n_detections = np.zeros((n_spec,), dtype=np.int32)
    det_centers = np.empty((n_spec,), dtype=object)
    det_probs = np.empty((n_spec,), dtype=object)
    for i in range(n_spec):
        det_centers[i] = np.asarray([], dtype=np.float32)
        det_probs[i] = np.asarray([], dtype=np.float32)

    model = WindowCnn()

    @jax.jit
    def _forward(batch: jnp.ndarray):
        cls_logit, off_scaled, nhi_scaled = model.apply({"params": params}, batch)
        prob = jax.nn.sigmoid(cls_logit)
        return prob, off_scaled, nhi_scaled

    stride = max(1, int(scan_stride_pix))
    nms_sep = float(nms_separation_aa)
    pix_idx = np.arange(n_lam, dtype=np.float32)
    for i in range(n_spec):
        cand = forest_idx.copy()
        cand = cand[::stride]
        cand = cand[lam[cand] <= lya_center_max]
        lo = float(valid_lam_min[i]) + float(fit_edge_buffer_aa) if np.isfinite(valid_lam_min[i]) else np.inf
        hi = float(valid_lam_max[i]) - float(fit_edge_buffer_aa) if np.isfinite(valid_lam_max[i]) else -np.inf
        cand = cand[(lam[cand] >= lo) & (lam[cand] <= hi)]
        if cand.size == 0:
            continue

        keep_centers: list[int] = []
        for ci in cand.tolist():
            wlo = int(ci - half)
            whi = int(ci + half + 1)
            vw = valid[i, wlo:whi]
            if float(np.mean(vw.astype(np.float32))) >= float(min_valid_frac):
                keep_centers.append(int(ci))
        if len(keep_centers) == 0:
            continue

        centers_arr = np.asarray(keep_centers, dtype=np.int32)
        feats = np.zeros((len(keep_centers), int(window_size), 8), dtype=np.float32)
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
                window_size=int(window_size),
            )

        p_all = np.full((len(keep_centers),), np.nan, dtype=np.float32)
        o_all = np.full((len(keep_centers),), np.nan, dtype=np.float32)
        n_all = np.full((len(keep_centers),), np.nan, dtype=np.float32)
        for k0 in range(0, len(keep_centers), int(batch_size)):
            sl = slice(k0, min(len(keep_centers), k0 + int(batch_size)))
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
        strong = list(strong_all)
        if strong_all and (not bool(disable_quality_filter)):
            trans_all = _voigt_transmission_grid(
                lambda_rest_aa=lam,
                centers_rest_aa=center_all[np.asarray(strong_all, dtype=np.int32)],
                log_nhi=n_all[np.asarray(strong_all, dtype=np.int32)],
                b_kms=float(b_kms),
            )
            strong = []
            for ik, k in enumerate(strong_all):
                q_pass, _q_dchi2, _q_corr, _q_ew_obs, _q_ew_mod = _candidate_quality_from_trans(
                    lambda_rest_aa=lam,
                    flux_i=flux[i],
                    err_i=err[i],
                    cont_i=cont[i],
                    weight_i=weight[i],
                    center_rest_aa=float(center_all[k]),
                    trans_model=trans_all[ik],
                    window_half_aa=float(quality_window_half_aa),
                    min_dchi2=float(quality_min_dchi2),
                    min_corr=float(quality_min_corr),
                    min_ew_aa=float(quality_min_ew_aa),
                    min_ew_model_frac=float(quality_min_ew_model_frac),
                )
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
            det_centers[i] = center_all[kept].astype(np.float32)
            det_probs[i] = p_all[kept].astype(np.float32)
            k0 = int(kept[0])
            center_sel = float(center_all[k0])
            nhi_sel = float(n_all[k0])
            if not bool(disable_fit_refine):
                center_sel, nhi_sel = _refine_center_lognhi_local(
                    lambda_rest_aa=lam,
                    t_obs=t[i],
                    sigma_t=sigma_t[i],
                    valid_i=valid[i],
                    weight_i=weight[i],
                    center_init_aa=float(center_sel),
                    lognhi_init=float(nhi_sel),
                    b_kms=float(b_kms),
                    center_half_aa=float(refine_center_half_aa),
                    center_step_aa=float(refine_center_step_aa),
                    window_half_aa=float(refine_window_half_aa),
                    lognhi_half=float(refine_lognhi_half),
                    lognhi_step=float(refine_lognhi_step),
                )
            pred_pos[i] = True
            centers_seed[i] = int(centers_arr[k0])
            prob[i] = float(p_all[k0])
            off_pred[i] = float(o_all[k0])
            nhi_pred[i] = float(nhi_sel)
            center_pred[i] = float(center_sel)
            center_pred_idx[i] = float(np.interp(center_sel, lam, pix_idx))

    pred_in_range = (
        np.isfinite(center_pred)
        & np.isfinite(valid_lam_min)
        & np.isfinite(valid_lam_max)
        & (center_pred >= (valid_lam_min + float(fit_edge_buffer_aa)))
        & (center_pred <= (valid_lam_max - float(fit_edge_buffer_aa)))
        & (center_pred <= float(lya_center_max))
    )
    pred_pos = pred_pos & valid_spec & pred_in_range & np.isfinite(prob) & np.isfinite(nhi_pred)
    z_abs_pred = np.full((n_spec,), np.nan, dtype=np.float32)
    good_pos = pred_pos & np.isfinite(center_pred) & np.isfinite(z_src)
    z_abs_pred[good_pos] = (center_pred[good_pos] * (1.0 + z_src[good_pos]) / 1215.67 - 1.0).astype(np.float32)
    return {
        "prob": prob.astype(np.float32),
        "pred_pos": pred_pos.astype(bool),
        "nhi_pred": nhi_pred.astype(np.float32),
        "center_pred": center_pred.astype(np.float32),
        "center_pred_idx": center_pred_idx.astype(np.float32),
        "off_pred": off_pred.astype(np.float32),
        "z_abs_pred": z_abs_pred.astype(np.float32),
        "n_detections_above_threshold": n_detections.astype(np.int32),
        "det_centers": det_centers,
        "det_probs": det_probs,
        "valid_spec": valid_spec.astype(bool),
        "valid_lam_min": valid_lam_min.astype(np.float32),
        "valid_lam_max": valid_lam_max.astype(np.float32),
    }


def _any_detection_match(det_centers: np.ndarray, center_true: np.ndarray, tol_aa: float) -> np.ndarray:
    n = int(center_true.shape[0])
    out = np.zeros((n,), dtype=bool)
    tol = float(tol_aa)
    for i in range(n):
        c0 = float(center_true[i])
        if not np.isfinite(c0):
            continue
        arr = np.asarray(det_centers[i], dtype=np.float32)
        if arr.size == 0:
            continue
        if np.any(np.isfinite(arr) & (np.abs(arr - c0) <= tol)):
            out[i] = True
    return out


def _ccdf_counts(values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    if values.size == 0:
        return np.zeros_like(grid, dtype=np.float32)
    out = np.zeros_like(grid, dtype=np.float32)
    for i, g in enumerate(grid.tolist()):
        out[i] = float(np.mean(values >= float(g)))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Injection-recovery test on real LATIS spectra: inject synthetic DLAs into observed spectra, "
            "rerun classifier, and estimate recovery/completeness + CCDF/dN/dX translation."
        )
    )
    parser.add_argument("--datadir", type=Path, default=Path("latis_v1.0"))
    parser.add_argument("--qso-exclude-file", type=Path, default=Path("QSO.txt"))
    parser.add_argument("--model-params-npy", type=Path, required=True)
    parser.add_argument("--model-summary-json", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.8)
    parser.add_argument("--window-size", type=int, default=257)
    parser.add_argument("--forest-rest-min-aa", type=float, default=1040.0)
    parser.add_argument("--forest-rest-max-aa", type=float, default=1200.0)
    parser.add_argument("--fit-edge-buffer-aa", type=float, default=10.0)
    parser.add_argument("--lya-peak-buffer-aa", type=float, default=30.0)
    parser.add_argument("--min-valid-frac", type=float, default=0.8)
    parser.add_argument("--scan-stride-pix", type=int, default=2)
    parser.add_argument("--nms-separation-aa", type=float, default=12.0)
    parser.add_argument("--disable-quality-filter", action="store_true")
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
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lognhi-min", type=float, default=20.3)
    parser.add_argument("--lognhi-max", type=float, default=22.2)
    parser.add_argument("--b-kms", type=float, default=30.0)
    parser.add_argument("--n-injections-per-spectrum", type=int, default=1)
    parser.add_argument("--center-tol-aa", type=float, default=8.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-spectra", type=int, default=0)
    parser.add_argument(
        "--z-bins",
        type=str,
        default="2.0-2.17,2.17-2.55,2.33-2.50,2.5-2.67,2.67-2.83,2.83-3.0",
    )
    parser.add_argument("--omega-m", type=float, default=0.31)
    parser.add_argument("--omega-lambda", type=float, default=0.69)
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    if not Path(args.model_params_npy).exists():
        raise FileNotFoundError(f"Missing model params: {args.model_params_npy}")
    if not Path(args.model_summary_json).exists():
        raise FileNotFoundError(f"Missing model summary: {args.model_summary_json}")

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

    qso_path = _resolve_qso_path(Path(args.qso_exclude_file))
    max_spec = int(args.max_spectra) if int(args.max_spectra) > 0 else None
    dataset = load_latis_lbg_restframe(
        datadir=Path(args.datadir),
        qso_exclude_file=qso_path,
        max_spectra=max_spec,
        seed=int(args.seed),
    )
    names = np.asarray(dataset.names, dtype=object)
    z_src = np.asarray(dataset.z, dtype=np.float32)
    lam = np.asarray(dataset.lambda_rest_aa, dtype=np.float32)
    flux = np.asarray(dataset.flux, dtype=np.float32)
    err = np.asarray(dataset.err, dtype=np.float32)
    cont = np.asarray(dataset.model_mfr, dtype=np.float32)
    weight = np.asarray(dataset.weight, dtype=np.float32)

    baseline = _run_inference(
        flux=flux,
        err=err,
        cont=cont,
        weight=weight,
        z_src=z_src,
        lam=lam,
        params=params,
        off_mean=off_mean,
        off_std=off_std,
        nhi_mean=nhi_mean,
        nhi_std=nhi_std,
        b_kms=float(args.b_kms),
        threshold=threshold,
        window_size=int(args.window_size),
        forest_rest_min_aa=float(args.forest_rest_min_aa),
        forest_rest_max_aa=float(args.forest_rest_max_aa),
        fit_edge_buffer_aa=float(args.fit_edge_buffer_aa),
        lya_peak_buffer_aa=float(args.lya_peak_buffer_aa),
        min_valid_frac=float(args.min_valid_frac),
        scan_stride_pix=int(args.scan_stride_pix),
        nms_separation_aa=float(args.nms_separation_aa),
        disable_quality_filter=bool(args.disable_quality_filter),
        quality_window_half_aa=float(args.quality_window_half_aa),
        quality_min_dchi2=float(args.quality_min_dchi2),
        quality_min_corr=float(args.quality_min_corr),
        quality_min_ew_aa=float(args.quality_min_ew_aa),
        quality_min_ew_model_frac=float(args.quality_min_ew_model_frac),
        disable_fit_refine=bool(args.disable_fit_refine),
        refine_center_half_aa=float(args.refine_center_half_aa),
        refine_center_step_aa=float(args.refine_center_step_aa),
        refine_window_half_aa=float(args.refine_window_half_aa),
        refine_lognhi_half=float(args.refine_lognhi_half),
        refine_lognhi_step=float(args.refine_lognhi_step),
        batch_size=int(args.batch_size),
    )

    valid_lam_min = np.asarray(baseline["valid_lam_min"], dtype=np.float32)
    valid_lam_max = np.asarray(baseline["valid_lam_max"], dtype=np.float32)
    lya_center_max = float(1215.67 - float(args.lya_peak_buffer_aa))
    center_low = np.maximum(float(args.forest_rest_min_aa), valid_lam_min + float(args.fit_edge_buffer_aa))
    center_high = np.minimum(float(args.forest_rest_max_aa), valid_lam_max - float(args.fit_edge_buffer_aa))
    center_high = np.minimum(center_high, float(lya_center_max))
    valid_center_source = (
        np.asarray(baseline["valid_spec"], dtype=bool)
        & np.isfinite(center_low)
        & np.isfinite(center_high)
        & (center_high > center_low)
    )
    if not np.any(valid_center_source):
        raise RuntimeError("No spectra satisfy buffered injection-center constraints.")

    rng = np.random.default_rng(int(args.seed))
    src_idx_all = np.repeat(np.arange(len(names), dtype=np.int32), int(args.n_injections_per_spectrum))
    n_inj_total = int(src_idx_all.size)
    center_true = np.full((n_inj_total,), np.nan, dtype=np.float32)
    lognhi_true = np.full((n_inj_total,), np.nan, dtype=np.float32)
    injectable = np.zeros((n_inj_total,), dtype=bool)
    for j in range(n_inj_total):
        i = int(src_idx_all[j])
        if not bool(valid_center_source[i]):
            continue
        low = float(center_low[i])
        high = float(center_high[i])
        center_true[j] = float(low + rng.random() * (high - low))
        lognhi_true[j] = float(rng.uniform(float(args.lognhi_min), float(args.lognhi_max)))
        injectable[j] = True

    flux_rep = flux[src_idx_all].astype(np.float32)
    err_rep = err[src_idx_all].astype(np.float32)
    cont_rep = cont[src_idx_all].astype(np.float32)
    weight_rep = weight[src_idx_all].astype(np.float32)
    z_src_rep = z_src[src_idx_all].astype(np.float32)
    names_rep = names[src_idx_all]

    flux_inj = flux_rep.copy()
    idx_valid_inj = np.where(injectable)[0]
    if idx_valid_inj.size > 0:
        trans = _voigt_transmission_grid(
            lambda_rest_aa=lam,
            centers_rest_aa=center_true[idx_valid_inj],
            log_nhi=lognhi_true[idx_valid_inj],
            b_kms=float(args.b_kms),
        )
        flux_inj[idx_valid_inj] = (flux_rep[idx_valid_inj] * trans).astype(np.float32)

    injected = _run_inference(
        flux=flux_inj,
        err=err_rep,
        cont=cont_rep,
        weight=weight_rep,
        z_src=z_src_rep,
        lam=lam,
        params=params,
        off_mean=off_mean,
        off_std=off_std,
        nhi_mean=nhi_mean,
        nhi_std=nhi_std,
        b_kms=float(args.b_kms),
        threshold=threshold,
        window_size=int(args.window_size),
        forest_rest_min_aa=float(args.forest_rest_min_aa),
        forest_rest_max_aa=float(args.forest_rest_max_aa),
        fit_edge_buffer_aa=float(args.fit_edge_buffer_aa),
        lya_peak_buffer_aa=float(args.lya_peak_buffer_aa),
        min_valid_frac=float(args.min_valid_frac),
        scan_stride_pix=int(args.scan_stride_pix),
        nms_separation_aa=float(args.nms_separation_aa),
        disable_quality_filter=bool(args.disable_quality_filter),
        quality_window_half_aa=float(args.quality_window_half_aa),
        quality_min_dchi2=float(args.quality_min_dchi2),
        quality_min_corr=float(args.quality_min_corr),
        quality_min_ew_aa=float(args.quality_min_ew_aa),
        quality_min_ew_model_frac=float(args.quality_min_ew_model_frac),
        disable_fit_refine=bool(args.disable_fit_refine),
        refine_center_half_aa=float(args.refine_center_half_aa),
        refine_center_step_aa=float(args.refine_center_step_aa),
        refine_window_half_aa=float(args.refine_window_half_aa),
        refine_lognhi_half=float(args.refine_lognhi_half),
        refine_lognhi_step=float(args.refine_lognhi_step),
        batch_size=int(args.batch_size),
    )

    base_pred_pos_rep = np.asarray(baseline["pred_pos"], dtype=bool)[src_idx_all]
    base_center_rep = np.asarray(baseline["center_pred"], dtype=np.float32)[src_idx_all]
    base_n_det_rep = np.asarray(baseline["n_detections_above_threshold"], dtype=np.int32)[src_idx_all]
    base_det_centers_rep = np.asarray(baseline["det_centers"], dtype=object)[src_idx_all]
    inj_pred_pos = np.asarray(injected["pred_pos"], dtype=bool)
    inj_center = np.asarray(injected["center_pred"], dtype=np.float32)
    inj_nhi = np.asarray(injected["nhi_pred"], dtype=np.float32)
    inj_prob = np.asarray(injected["prob"], dtype=np.float32)
    inj_valid_spec = np.asarray(injected["valid_spec"], dtype=bool)
    inj_n_det = np.asarray(injected["n_detections_above_threshold"], dtype=np.int32)
    inj_det_centers = np.asarray(injected["det_centers"], dtype=object)

    center_tol = float(args.center_tol_aa)
    base_match_any = _any_detection_match(base_det_centers_rep, center_true, center_tol)
    inj_match_any = _any_detection_match(inj_det_centers, center_true, center_tol)
    base_match = injectable & inj_valid_spec & base_match_any
    inj_match = injectable & inj_valid_spec & inj_match_any
    incremental_denom = injectable & inj_valid_spec & (~base_match)
    incremental_match = inj_match & (~base_match)

    z_abs_true = np.full((n_inj_total,), np.nan, dtype=np.float32)
    z_abs_true[injectable] = (center_true[injectable] * (1.0 + z_src_rep[injectable]) / 1215.67 - 1.0).astype(np.float32)

    n_injectable = int(np.sum(injectable & inj_valid_spec))
    n_base_match = int(np.sum(base_match))
    n_inj_match = int(np.sum(inj_match))
    naive_recovery = float(n_inj_match / max(n_injectable, 1))
    n_inc_denom = int(np.sum(incremental_denom))
    n_inc_match = int(np.sum(incremental_match))
    incremental_recovery = float(n_inc_match / max(n_inc_denom, 1))

    log_bins = [(20.3, 20.7), (20.7, 21.1), (21.1, 21.5), (21.5, 22.2)]
    z_bins = _parse_z_bins(str(args.z_bins))
    bin_rows: list[dict] = []
    for lo, hi in log_bins:
        m = injectable & inj_valid_spec & (lognhi_true >= float(lo)) & (lognhi_true < float(hi))
        m_inc = m & (~base_match)
        row = {
            "bin_type": "lognhi",
            "bin_label": f"{lo:.2f}-{hi:.2f}",
            "bin_min": float(lo),
            "bin_max": float(hi),
            "n_total": int(np.sum(m)),
            "n_recovered_naive": int(np.sum(inj_match & m)),
            "recovery_naive": float(np.sum(inj_match & m) / max(np.sum(m), 1)),
            "n_incremental_denom": int(np.sum(m_inc)),
            "n_recovered_incremental": int(np.sum(incremental_match & m)),
            "recovery_incremental": float(np.sum(incremental_match & m) / max(np.sum(m_inc), 1)),
        }
        bin_rows.append(row)
    for ib, (z0, z1, label) in enumerate(z_bins):
        m = injectable & inj_valid_spec & np.isfinite(z_abs_true) & (z_abs_true >= float(z0))
        if ib == len(z_bins) - 1:
            m = m & (z_abs_true <= float(z1))
        else:
            m = m & (z_abs_true < float(z1))
        m_inc = m & (~base_match)
        row = {
            "bin_type": "z_abs",
            "bin_label": str(label),
            "bin_min": float(z0),
            "bin_max": float(z1),
            "n_total": int(np.sum(m)),
            "n_recovered_naive": int(np.sum(inj_match & m)),
            "recovery_naive": float(np.sum(inj_match & m) / max(np.sum(m), 1)),
            "n_incremental_denom": int(np.sum(m_inc)),
            "n_recovered_incremental": int(np.sum(incremental_match & m)),
            "recovery_incremental": float(np.sum(incremental_match & m) / max(np.sum(m_inc), 1)),
        }
        bin_rows.append(row)

    base_obs = np.asarray(baseline["nhi_pred"], dtype=np.float32)
    base_pos = np.asarray(baseline["pred_pos"], dtype=bool) & np.isfinite(base_obs)
    obs_vals = base_obs[base_pos]
    grid = np.linspace(float(args.lognhi_min), float(args.lognhi_max), 120, dtype=np.float32)
    n_obs_ge = np.asarray([np.sum(obs_vals >= float(g)) for g in grid], dtype=np.float32)

    c_naive = np.full_like(grid, np.nan, dtype=np.float32)
    c_inc = np.full_like(grid, np.nan, dtype=np.float32)
    for i, g in enumerate(grid.tolist()):
        m_naive = injectable & inj_valid_spec & (lognhi_true >= float(g))
        m_inc = incremental_denom & (lognhi_true >= float(g))
        c_naive[i] = float(np.sum(inj_match & m_naive) / max(np.sum(m_naive), 1))
        c_inc[i] = float(np.sum(incremental_match & m_inc) / max(np.sum(m_inc), 1))

    c_min = 0.05
    n_corr_naive = n_obs_ge / np.maximum(c_naive, c_min)
    n_corr_inc = n_obs_ge / np.maximum(c_inc, c_min)
    ccdf_raw = _ccdf_counts(obs_vals, grid)
    ccdf_corr_naive = n_corr_naive / max(float(n_corr_naive[0]) if n_corr_naive.size > 0 else 1.0, 1e-8)
    ccdf_corr_inc = n_corr_inc / max(float(n_corr_inc[0]) if n_corr_inc.size > 0 else 1.0, 1e-8)

    z_lo, z_hi, path_valid = _compute_sightline_z_bounds(
        z_src=z_src,
        valid_lam_min=np.asarray(baseline["valid_lam_min"], dtype=np.float32),
        valid_lam_max=np.asarray(baseline["valid_lam_max"], dtype=np.float32),
        forest_rest_min_aa=float(args.forest_rest_min_aa),
        forest_rest_max_aa=float(args.forest_rest_max_aa),
        fit_edge_buffer_aa=float(args.fit_edge_buffer_aa),
        lya_peak_buffer_aa=float(args.lya_peak_buffer_aa),
    )
    delta_x_total, n_path = _sum_delta_x_intersections(
        z_lo=z_lo,
        z_hi=z_hi,
        valid=path_valid,
        omega_m=float(args.omega_m),
        omega_lambda=float(args.omega_lambda),
    )
    dndx_raw = n_obs_ge / max(delta_x_total, 1e-8)
    dndx_corr_naive = n_corr_naive / max(delta_x_total, 1e-8)
    dndx_corr_inc = n_corr_inc / max(delta_x_total, 1e-8)

    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(9.0, 9.5), sharex=True)
    ax0.plot(grid, c_naive, color="#377eb8", lw=1.6, label="Completeness naive")
    ax0.plot(grid, c_inc, color="#e41a1c", lw=1.6, ls="--", label="Completeness incremental")
    ax0.set_ylabel("Recovery fraction")
    ax0.set_ylim(0.0, 1.05)
    ax0.grid(True, alpha=0.2)
    ax0.legend(frameon=False)

    ax1.plot(grid, dndx_raw, color="0.25", lw=1.4, label="Raw cumulative dN/dX")
    ax1.plot(grid, dndx_corr_naive, color="#377eb8", lw=1.5, label="Completeness-corrected (naive)")
    ax1.plot(grid, dndx_corr_inc, color="#e41a1c", lw=1.5, ls="--", label="Completeness-corrected (incremental)")
    ax1.set_yscale("log")
    ax1.set_xlabel(r"$\log_{10} N_{\mathrm{HI}}$")
    ax1.set_ylabel(r"$(dN/dX)_{\geq x}$")
    ax1.grid(True, alpha=0.2, which="both")
    ax1.legend(frameon=False)
    fig.tight_layout()
    out_plot = outdir / "injection_recovery_completeness_and_dndx.png"
    fig.savefig(out_plot, dpi=220)
    plt.close(fig)

    fig2, ax2 = plt.subplots(1, 1, figsize=(8.4, 5.2))
    ax2.plot(grid, ccdf_raw, color="0.25", lw=1.6, label="Observed inferred CCDF")
    ax2.plot(grid, ccdf_corr_naive, color="#377eb8", lw=1.6, label="Corrected CCDF (naive)")
    ax2.plot(grid, ccdf_corr_inc, color="#e41a1c", lw=1.6, ls="--", label="Corrected CCDF (incremental)")
    ax2.set_yscale("log")
    ax2.set_ylim(1e-4, 1.05)
    ax2.set_xlabel(r"$\log_{10} N_{\mathrm{HI}}$")
    ax2.set_ylabel(r"$P(\log N_{\mathrm{HI}} \geq x)$")
    ax2.grid(True, alpha=0.2, which="both")
    ax2.legend(frameon=False)
    fig2.tight_layout()
    out_ccdf = outdir / "injection_recovery_ccdf_translation.png"
    fig2.savefig(out_ccdf, dpi=220)
    plt.close(fig2)

    out_grid_csv = outdir / "injection_recovery_ccdf_dndx_grid.csv"
    with out_grid_csv.open("w", newline="", encoding="utf-8") as file_handle:
        writer = csv.DictWriter(
            file_handle,
            fieldnames=[
                "lognhi_threshold",
                "n_obs_ge",
                "completeness_naive",
                "completeness_incremental",
                "ccdf_raw",
                "ccdf_corrected_naive",
                "ccdf_corrected_incremental",
                "cum_dndx_raw",
                "cum_dndx_corrected_naive",
                "cum_dndx_corrected_incremental",
            ],
        )
        writer.writeheader()
        for i in range(len(grid)):
            writer.writerow(
                {
                    "lognhi_threshold": float(grid[i]),
                    "n_obs_ge": float(n_obs_ge[i]),
                    "completeness_naive": float(c_naive[i]),
                    "completeness_incremental": float(c_inc[i]),
                    "ccdf_raw": float(ccdf_raw[i]),
                    "ccdf_corrected_naive": float(ccdf_corr_naive[i]),
                    "ccdf_corrected_incremental": float(ccdf_corr_inc[i]),
                    "cum_dndx_raw": float(dndx_raw[i]),
                    "cum_dndx_corrected_naive": float(dndx_corr_naive[i]),
                    "cum_dndx_corrected_incremental": float(dndx_corr_inc[i]),
                }
            )

    out_bins_csv = outdir / "injection_recovery_by_bin.csv"
    with out_bins_csv.open("w", newline="", encoding="utf-8") as file_handle:
        writer = csv.DictWriter(
            file_handle,
            fieldnames=[
                "bin_type",
                "bin_label",
                "bin_min",
                "bin_max",
                "n_total",
                "n_recovered_naive",
                "recovery_naive",
                "n_incremental_denom",
                "n_recovered_incremental",
                "recovery_incremental",
            ],
        )
        writer.writeheader()
        for row in bin_rows:
            writer.writerow(row)

    out_npz = outdir / "injection_recovery_data.npz"
    np.savez_compressed(
        out_npz,
        src_idx=src_idx_all.astype(np.int32),
        names=names_rep.astype(object),
        z_src=z_src_rep.astype(np.float32),
        center_true=center_true.astype(np.float32),
        lognhi_true=lognhi_true.astype(np.float32),
        z_abs_true=z_abs_true.astype(np.float32),
        injectable=injectable.astype(np.int8),
        base_match=base_match.astype(np.int8),
        inj_match=inj_match.astype(np.int8),
        incremental_match=incremental_match.astype(np.int8),
        base_prob=baseline["prob"][src_idx_all].astype(np.float32),
        base_pred_pos=base_pred_pos_rep.astype(np.int8),
        base_n_detections=base_n_det_rep.astype(np.int32),
        base_lognhi=baseline["nhi_pred"][src_idx_all].astype(np.float32),
        base_center=base_center_rep.astype(np.float32),
        inj_prob=inj_prob.astype(np.float32),
        inj_pred_pos=inj_pred_pos.astype(np.int8),
        inj_n_detections=inj_n_det.astype(np.int32),
        inj_lognhi=inj_nhi.astype(np.float32),
        inj_center=inj_center.astype(np.float32),
        threshold=np.float32(threshold),
    )

    summary = {
        "config": {
            "datadir": str(args.datadir),
            "qso_exclude_file": str(qso_path) if qso_path is not None else None,
            "model_params_npy": str(args.model_params_npy),
            "model_summary_json": str(args.model_summary_json),
            "threshold": float(threshold),
            "window_size": int(args.window_size),
            "forest_rest_min_aa": float(args.forest_rest_min_aa),
            "forest_rest_max_aa": float(args.forest_rest_max_aa),
            "fit_edge_buffer_aa": float(args.fit_edge_buffer_aa),
            "lya_peak_buffer_aa": float(args.lya_peak_buffer_aa),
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
            "lognhi_min": float(args.lognhi_min),
            "lognhi_max": float(args.lognhi_max),
            "b_kms": float(args.b_kms),
            "n_injections_per_spectrum": int(args.n_injections_per_spectrum),
            "center_tolerance_aa": float(args.center_tol_aa),
            "seed": int(args.seed),
            "z_bins": str(args.z_bins),
            "omega_m": float(args.omega_m),
            "omega_lambda": float(args.omega_lambda),
        },
        "sample": {
            "n_spectra": int(len(names)),
            "n_injections_total": int(n_inj_total),
            "n_injectable_and_valid": int(n_injectable),
            "n_baseline_match_to_injected_location": int(n_base_match),
            "n_recovered_naive": int(n_inj_match),
            "naive_recovery": float(naive_recovery),
            "n_incremental_denom": int(n_inc_denom),
            "n_recovered_incremental": int(n_inc_match),
            "incremental_recovery": float(incremental_recovery),
        },
        "survey_path": {
            "delta_x_total": float(delta_x_total),
            "n_sightlines_with_path": int(n_path),
        },
        "translation": {
            "dndx_raw_at_min_lognhi": float(dndx_raw[0]),
            "dndx_corr_naive_at_min_lognhi": float(dndx_corr_naive[0]),
            "dndx_corr_incremental_at_min_lognhi": float(dndx_corr_inc[0]),
            "ccdf_raw_at_max_lognhi": float(ccdf_raw[-1]),
            "ccdf_corr_naive_at_max_lognhi": float(ccdf_corr_naive[-1]),
            "ccdf_corr_incremental_at_max_lognhi": float(ccdf_corr_inc[-1]),
        },
        "outputs": {
            "ccdf_dndx_grid_csv": str(out_grid_csv),
            "recovery_by_bin_csv": str(out_bins_csv),
            "diagnostic_plot_png": str(out_plot),
            "ccdf_translation_png": str(out_ccdf),
            "recovery_npz": str(out_npz),
        },
    }
    out_summary = outdir / "injection_recovery_summary.json"
    out_summary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"Wrote: {out_grid_csv}")
    print(f"Wrote: {out_bins_csv}")
    print(f"Wrote: {out_plot}")
    print(f"Wrote: {out_ccdf}")
    print(f"Wrote: {out_npz}")
    print(f"Wrote: {out_summary}")
    print(f"Recovery naive={naive_recovery:.3f} ({n_inj_match}/{max(n_injectable,1)})")
    print(f"Recovery incremental={incremental_recovery:.3f} ({n_inc_match}/{max(n_inc_denom,1)})")
    print(
        f"dN/dX raw={float(dndx_raw[0]):.4g}, "
        f"corrected_naive={float(dndx_corr_naive[0]):.4g}, "
        f"corrected_incremental={float(dndx_corr_inc[0]):.4g}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
