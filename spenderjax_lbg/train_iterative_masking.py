from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.training import train_state

from .emission_lines import emission_line_mask, load_emission_lines
from .latis_data import LatisLbgRestFrame, load_latis_lbg_restframe
from .model import MlpAutoencoder, TrainConfig


@dataclass(frozen=True)
class MaskingConfig:
    min_dw_aa: float = 4.0
    max_dw_aa: float = 16.0
    dw_scale: float = 8.0  # dw = dw_scale / median_snr
    blue_max_aa: float = 1216.0
    c_lyb: float = 0.8
    c_lya: float = 1.1
    c_red: float = 3.0
    lyb_edge_aa: float = 1026.0
    lya_edge_aa: float = 1216.0


def _smoothness_penalty(recon: jnp.ndarray) -> jnp.ndarray:
    d2 = recon[:, 2:] - 2.0 * recon[:, 1:-1] + recon[:, :-2]
    return jnp.mean(d2 * d2)


def _latent_variance_covariance_losses(latent: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    # VICReg-style: encourage non-collapsed, decorrelated latent space.
    b, d = latent.shape
    centered = latent - jnp.mean(latent, axis=0, keepdims=True)
    cov = (centered.T @ centered) / jnp.maximum(b - 1, 1)
    var = jnp.diag(cov)

    eps = 1e-6
    std = jnp.sqrt(jnp.maximum(var, 0.0) + eps)
    var_loss = jnp.mean(jnp.square(jnp.maximum(1.0 - std, 0.0)))

    off = cov - jnp.diag(var)
    cov_loss = jnp.mean(off * off)
    return var_loss, cov_loss


def _pairwise_flux_distance_loss(flux: jnp.ndarray, w: jnp.ndarray, latent: jnp.ndarray) -> jnp.ndarray:
    # Encourage the latent geometry to preserve the (masked) flux geometry within a batch.
    # Uses weighted mean squared distance in flux space, with weights w_i * w_j per pair.
    # This is an O(B^2) regularizer; keep batch sizes moderate.
    wx2 = w * (flux * flux)
    wx = w * flux

    sumw = w @ w.T  # (B,B)
    a = wx2 @ w.T  # sum_k w_i x_i^2 w_j
    b = w @ wx2.T  # sum_k w_i w_j x_j^2
    cross = wx @ wx.T  # sum_k w_i x_i w_j x_j
    num = a + b - 2.0 * cross
    d_flux = num / (sumw + 1e-6)

    l2 = jnp.sum(latent * latent, axis=1)
    d_lat = l2[:, None] + l2[None, :] - 2.0 * (latent @ latent.T)

    # Normalize by mean off-diagonal distance to make scale roughly invariant.
    offdiag = 1.0 - jnp.eye(d_lat.shape[0], dtype=d_lat.dtype)
    valid = offdiag * (sumw > 0).astype(d_lat.dtype)

    flux_scale = jnp.sum(d_flux * valid) / jnp.maximum(jnp.sum(valid), 1.0)
    lat_scale = jnp.sum(d_lat * offdiag) / jnp.maximum(jnp.sum(offdiag), 1.0)

    d_flux_n = d_flux / jnp.maximum(flux_scale, 1e-6)
    d_lat_n = d_lat / jnp.maximum(lat_scale, 1e-6)
    diff = (d_lat_n - d_flux_n) * valid
    return jnp.sum(diff * diff) / jnp.maximum(jnp.sum(valid), 1.0)


def _loss_fn(params, apply_fn, batch, *, smooth_lambda: float) -> tuple[jnp.ndarray, dict]:
    flux_in, flux_target, err, w, z = batch
    recon, latent = apply_fn({"params": params}, flux_in, z)

    eps = 1e-6
    flux_safe = jnp.nan_to_num(flux_target, nan=0.0, posinf=0.0, neginf=0.0)
    err_safe = jnp.nan_to_num(err, nan=1.0, posinf=1.0, neginf=1.0)
    resid = (recon - flux_safe) / (err_safe + eps)
    chi2 = (resid * resid) * w
    denom = jnp.maximum(jnp.sum(w), 1.0)
    chi2_mean = jnp.sum(chi2) / denom

    smooth = _smoothness_penalty(recon)
    var_loss, cov_loss = _latent_variance_covariance_losses(latent)
    sim_loss = _pairwise_flux_distance_loss(flux_in, w, latent)

    loss = chi2_mean + smooth_lambda * smooth
    # Optional regularizers (set lambdas to 0 to disable).
    loss = loss
    return loss, {"chi2": chi2_mean, "smooth": smooth, "var": var_loss, "cov": cov_loss, "sim": sim_loss}


def _make_state(model: MlpAutoencoder, cfg: TrainConfig, *, nlam: int) -> train_state.TrainState:
    key = jax.random.PRNGKey(cfg.seed)
    dummy_flux = jnp.zeros((1, nlam), dtype=jnp.float32)
    dummy_z = jnp.zeros((1,), dtype=jnp.float32)
    params = model.init(key, dummy_flux, dummy_z)["params"]
    tx = optax.chain(optax.clip_by_global_norm(cfg.grad_clip_norm), optax.adam(cfg.learning_rate))
    return train_state.TrainState.create(apply_fn=model.apply, params=params, tx=tx)


@jax.jit
def _train_step(
    state: train_state.TrainState,
    batch,
    *,
    smooth_lambda: float,
    similarity_lambda: float,
    variance_lambda: float,
    covariance_lambda: float,
):
    def loss_with_regs(params):
        (base_loss, metrics) = _loss_fn(params, state.apply_fn, batch, smooth_lambda=smooth_lambda)
        loss = base_loss + similarity_lambda * metrics["sim"] + variance_lambda * metrics["var"] + covariance_lambda * metrics["cov"]
        metrics = dict(metrics)
        metrics["loss_total"] = loss
        return loss, metrics

    (loss, metrics), grads = jax.value_and_grad(loss_with_regs, has_aux=True)(state.params)
    state = state.apply_gradients(grads=grads)
    return state, loss, metrics


def _iter_batches(rng: np.random.Generator, n: int, batch_size: int):
    idx = np.arange(n)
    rng.shuffle(idx)
    # Drop the remainder to keep batch shapes static (avoids JIT recompiles).
    n_full = (n // batch_size) * batch_size
    for i in range(0, n_full, batch_size):
        yield idx[i : i + batch_size]


def _coarse_absorption_mask_one(
    lambda_rest: np.ndarray,
    flux: np.ndarray,
    err: np.ndarray,
    weight: np.ndarray,
    recon: np.ndarray,
    cfg: MaskingConfig,
) -> np.ndarray:
    good = (weight > 0) & np.isfinite(flux) & np.isfinite(err) & (err > 0)
    if not np.any(good):
        return np.zeros_like(weight, dtype=bool)

    blue = good & (lambda_rest < cfg.blue_max_aa)
    snr = np.abs(flux[blue]) / err[blue]
    med_snr = np.nanmedian(snr) if np.any(np.isfinite(snr)) else np.nan
    if not np.isfinite(med_snr) or med_snr <= 0:
        med_snr = 1.0

    dw = float(np.clip(cfg.dw_scale / med_snr, cfg.min_dw_aa, cfg.max_dw_aa))
    edges = np.arange(lambda_rest[0] - 0.4, lambda_rest[-1] + 0.4 + dw, dw, dtype=np.float32)
    if len(edges) < 3:
        return np.zeros_like(weight, dtype=bool)

    bin_idx = np.digitize(lambda_rest, edges, right=False) - 1
    bin_idx = np.clip(bin_idx, 0, len(edges) - 2)
    centers = 0.5 * (edges[:-1] + edges[1:])

    absorb_bins = np.zeros(len(edges) - 1, dtype=bool)
    for b in range(len(absorb_bins)):
        inb = bin_idx == b
        inb &= good
        if not np.any(inb):
            continue
        fbin = flux[inb]
        rbin = recon[inb]
        ebin = err[inb]
        if not (np.any(np.isfinite(fbin)) and np.any(np.isfinite(rbin)) and np.any(np.isfinite(ebin))):
            continue
        f = np.nanmean(fbin)
        r = np.nanmean(rbin)
        e = np.sqrt(np.nansum(ebin ** 2)) / np.count_nonzero(inb)

        if not (np.isfinite(f) and np.isfinite(r) and np.isfinite(e) and e > 0):
            continue

        lamc = float(centers[b])
        if lamc < cfg.lyb_edge_aa:
            c = cfg.c_lyb
        elif lamc < cfg.lya_edge_aa:
            c = cfg.c_lya
        else:
            c = cfg.c_red

        absorb_bins[b] = (r - f) > (c * e)

    return absorb_bins[bin_idx]


@dataclass(frozen=True)
class TrainResult:
    state: train_state.TrainState
    final_weight: np.ndarray
    history: list[dict]


def train_spenderjax_like(
    dataset: LatisLbgRestFrame,
    *,
    train_cfg: TrainConfig,
    mask_cfg: MaskingConfig,
    n_iters: int = 4,
    outdir: Path | None = None,
    save_per_iter_checkpoints: bool = True,
    mask_emission_lines: bool = False,
    emission_lines_path: Path | None = None,
    emission_half_width_aa: float = 10.0,
    emission_good_only: bool = True,
) -> TrainResult:
    n, nlam = dataset.flux.shape
    lambda_rest = dataset.lambda_rest_aa

    weight = np.array(dataset.weight, copy=True)
    if mask_emission_lines:
        if emission_lines_path is None:
            raise ValueError("mask_emission_lines=True requires emission_lines_path")
        lines = load_emission_lines(emission_lines_path)
        em_mask = emission_line_mask(
            lambda_rest,
            lines,
            half_width_aa=emission_half_width_aa,
            good_only=emission_good_only,
        )
        weight[:, em_mask] = 0.0

    model = MlpAutoencoder(nlam=nlam, latent_dim=train_cfg.latent_dim, hidden=train_cfg.hidden)
    state = _make_state(model, train_cfg, nlam=nlam)

    flux_target = jnp.asarray(dataset.flux, dtype=jnp.float32)
    flux_base = jnp.nan_to_num(flux_target, nan=0.0, posinf=0.0, neginf=0.0)
    err = jnp.asarray(dataset.err, dtype=jnp.float32)
    z = jnp.asarray(dataset.z, dtype=jnp.float32)

    rng = np.random.default_rng(train_cfg.seed)
    history: list[dict] = []

    for it in range(n_iters):
        if outdir is not None:
            outdir.mkdir(parents=True, exist_ok=True)
            np.save(outdir / f"weights_train_iter{it}.npy", weight.astype(np.float32))

        w = jnp.asarray(weight, dtype=jnp.float32)

        for epoch in range(train_cfg.epochs):
            losses = []
            chis = []
            smooths = []
            sims = []
            vars_ = []
            covs = []
            for batch_idx in _iter_batches(rng, n, train_cfg.batch_size):
                b = jnp.asarray(batch_idx, dtype=jnp.int32)
                wb_np = weight[batch_idx].astype(np.float32, copy=False)
                if train_cfg.random_mask_frac > 0:
                    keep = (rng.random(wb_np.shape) >= float(train_cfg.random_mask_frac)).astype(np.float32)
                    wb_np = wb_np * keep
                wb = jnp.asarray(wb_np, dtype=jnp.float32)
                flux_in = jnp.where(wb > 0, flux_base[b], 0.0)
                batch = (flux_in, flux_target[b], err[b], wb, z[b])
                state, loss, metrics = _train_step(
                    state,
                    batch,
                    smooth_lambda=train_cfg.smooth_lambda,
                    similarity_lambda=train_cfg.similarity_lambda,
                    variance_lambda=train_cfg.variance_lambda,
                    covariance_lambda=train_cfg.covariance_lambda,
                )
                losses.append(float(loss))
                chis.append(float(metrics["chi2"]))
                smooths.append(float(metrics["smooth"]))
                sims.append(float(metrics["sim"]))
                vars_.append(float(metrics["var"]))
                covs.append(float(metrics["cov"]))

            history.append(
                {
                    "iter": it,
                    "epoch": epoch,
                    "loss": float(np.mean(losses)) if losses else float("nan"),
                    "chi2": float(np.mean(chis)) if chis else float("nan"),
                    "smooth": float(np.mean(smooths)) if smooths else float("nan"),
                    "sim": float(np.mean(sims)) if sims else float("nan"),
                    "var": float(np.mean(vars_)) if vars_ else float("nan"),
                    "cov": float(np.mean(covs)) if covs else float("nan"),
                    "mean_weight": float(np.mean(weight)),
                }
            )

        if outdir is not None and save_per_iter_checkpoints:
            ckpt = {
                "params": jax.device_get(state.params),
                "train_cfg": train_cfg.__dict__,
                "mask_cfg": mask_cfg.__dict__,
                "iter": it,
            }
            np.save(outdir / f"checkpoint_iter{it}.npy", ckpt, allow_pickle=True)

        # Update weights by identifying absorption relative to the current recon.
        recon = []
        for i0 in range(0, n, 256):
            sl = slice(i0, min(n, i0 + 256))
            ws = w[sl]
            flux_in = jnp.where(ws > 0, flux_base[sl], 0.0)
            r, _ = model.apply({"params": state.params}, flux_in, z[sl])
            recon.append(np.asarray(r))
        recon = np.concatenate(recon, axis=0)

        new_absorb = np.zeros_like(weight, dtype=bool)
        for i in range(n):
            new_absorb[i] = _coarse_absorption_mask_one(
                lambda_rest,
                np.asarray(dataset.flux[i]),
                np.asarray(dataset.err[i]),
                weight[i],
                recon[i],
                mask_cfg,
            )

        weight[new_absorb] = 0.0
        if mask_emission_lines:
            weight[:, em_mask] = 0.0

        if outdir is not None:
            np.save(outdir / f"weights_iter{it}.npy", weight.astype(np.float32))

    return TrainResult(state=state, final_weight=weight, history=history)


def train_latis_cli(argv: list[str] | None = None) -> int:
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Train a SpenderQ-like masking autoencoder on LATIS LBG spectra (JAX/Flax).")
    parser.add_argument("--datadir", type=Path, default=Path("latis_v1.0"))
    parser.add_argument("--outdir", type=Path, default=Path("agent_examples/spenderjax_lbg"))
    parser.add_argument("--max-spectra", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--qso-exclude-file",
        type=Path,
        default=Path("QSO.txt"),
        help="Optional text file of object IDs to exclude as mis-labeled QSOs (default: QSO.txt; also tries QSO).",
    )
    parser.add_argument(
        "--no-qso-exclude",
        action="store_true",
        help="Disable the custom QSO exclusion list.",
    )

    parser.add_argument("--latent-dim", type=int, default=10)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--iters", type=int, default=4)
    parser.add_argument("--random-mask-frac", type=float, default=0.1, help="Randomly mask this fraction of pixels each epoch (regularization).")
    parser.add_argument("--smooth-lambda", type=float, default=1e-3)
    parser.add_argument("--similarity-lambda", type=float, default=0.0)
    parser.add_argument("--variance-lambda", type=float, default=0.0)
    parser.add_argument("--covariance-lambda", type=float, default=0.0)

    parser.add_argument("--mask-emission-lines", action="store_true")
    parser.add_argument("--emission-lines-path", type=Path, default=Path("data/emission-lines.txt"))
    parser.add_argument("--emission-half-width-aa", type=float, default=10.0)
    parser.add_argument("--emission-good-only", action="store_true")

    parser.add_argument("--c-lyb", type=float, default=MaskingConfig.c_lyb, help="Mask threshold for λ_rest < 1026Å.")
    parser.add_argument("--c-lya", type=float, default=MaskingConfig.c_lya, help="Mask threshold for 1026Å < λ_rest < 1216Å.")
    parser.add_argument("--c-red", type=float, default=MaskingConfig.c_red, help="Mask threshold for λ_rest > 1216Å.")

    args = parser.parse_args(argv)

    qso_exclude_file = None if args.no_qso_exclude else args.qso_exclude_file
    dataset = load_latis_lbg_restframe(
        datadir=args.datadir,
        qso_exclude_file=qso_exclude_file,
        max_spectra=args.max_spectra,
        seed=args.seed,
    )

    train_cfg = TrainConfig(
        latent_dim=args.latent_dim,
        learning_rate=args.lr,
        grad_clip_norm=1.0,
        batch_size=args.batch_size,
        epochs=args.epochs,
        random_mask_frac=args.random_mask_frac,
        smooth_lambda=args.smooth_lambda,
        similarity_lambda=args.similarity_lambda,
        variance_lambda=args.variance_lambda,
        covariance_lambda=args.covariance_lambda,
        seed=args.seed,
    )
    mask_cfg = MaskingConfig(c_lyb=args.c_lyb, c_lya=args.c_lya, c_red=args.c_red)
    result = train_spenderjax_like(
        dataset,
        train_cfg=train_cfg,
        mask_cfg=mask_cfg,
        n_iters=args.iters,
        outdir=args.outdir,
        mask_emission_lines=args.mask_emission_lines,
        emission_lines_path=args.emission_lines_path,
        emission_half_width_aa=args.emission_half_width_aa,
        emission_good_only=args.emission_good_only,
    )

    args.outdir.mkdir(parents=True, exist_ok=True)
    (args.outdir / "history.json").write_text(json.dumps(result.history, indent=2))
    (args.outdir / "names.txt").write_text("\n".join(dataset.names))
    np.save(args.outdir / "z.npy", np.asarray(dataset.z))
    np.save(args.outdir / "lambda_rest_aa.npy", np.asarray(dataset.lambda_rest_aa))

    ckpt = {
        "params": jax.device_get(result.state.params),
        "train_cfg": train_cfg.__dict__,
        "mask_cfg": mask_cfg.__dict__,
    }
    np.save(args.outdir / "checkpoint.npy", ckpt, allow_pickle=True)

    print(f"Wrote: {args.outdir / 'history.json'}")
    print(f"Wrote: {args.outdir / 'checkpoint.npy'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(train_latis_cli())
