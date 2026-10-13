#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from spenderjax_lbg.emission_lines import load_emission_lines
from spenderjax_lbg.latis_data import load_latis_lbg_restframe
from spenderjax_lbg.model import TrainConfig
from spenderjax_lbg.train_iterative_masking import MaskingConfig, train_spenderjax_like


def _median_snr(flux: np.ndarray, err: np.ndarray, weight: np.ndarray, w: np.ndarray) -> float:
    good = (weight > 0) & w & np.isfinite(flux) & np.isfinite(err) & (err > 0)
    if not np.any(good):
        return float("nan")
    return float(np.nanmedian(np.abs(flux[good]) / err[good]))


def _plot_latent_pairs(
    outpath: Path,
    latent: np.ndarray,
    color: np.ndarray,
    *,
    title: str,
    color_label: str,
    cmap: str = "viridis",
) -> None:
    n, d = latent.shape
    if d < 2:
        return

    # Robust axis limits to avoid a single outlier blowing up the scaling.
    lims = []
    for k in range(d):
        x = latent[:, k]
        x = x[np.isfinite(x)]
        if x.size == 0:
            lims.append((-1.0, 1.0))
            continue
        lo = float(np.nanpercentile(x, 1.0))
        hi = float(np.nanpercentile(x, 99.0))
        if not (np.isfinite(lo) and np.isfinite(hi)) or lo == hi:
            lo, hi = float(np.nanmin(x)), float(np.nanmax(x))
            if lo == hi:
                lo, hi = lo - 1.0, hi + 1.0
        lims.append((lo, hi))

    c = color.astype(np.float32)
    c_good = c[np.isfinite(c)]
    vmin = float(np.nanpercentile(c_good, 1.0)) if c_good.size else None
    vmax = float(np.nanpercentile(c_good, 99.0)) if c_good.size else None

    side = max(6.5, 2.6 * (d - 1))
    fig, axes = plt.subplots(
        d - 1,
        d - 1,
        figsize=(side, side),
        sharex="col",
        sharey="row",
    )
    if (d - 1) == 1:
        axes = np.asarray([[axes]])

    mappable = None
    used_axes = []
    for i in range(1, d):
        for j in range(d - 1):
            ax = axes[i - 1, j]
            if j >= i:
                ax.axis("off")
                continue
            x = latent[:, j]
            y = latent[:, i]
            mappable = ax.scatter(
                x,
                y,
                c=c,
                s=6,
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
                alpha=0.7,
                linewidths=0,
            )
            used_axes.append(ax)
            ax.set_xlim(lims[j])
            ax.set_ylim(lims[i])
            ax.grid(True, alpha=0.15)

            if j == 0:
                ax.set_ylabel(f"z{i}")
            if i == (d - 1):
                ax.set_xlabel(f"z{j}")

    fig.suptitle(title, y=0.995)
    # Layout first, then create an aligned colorbar axis matching the grid bbox.
    fig.tight_layout(rect=[0.0, 0.0, 0.90, 0.96])

    if mappable is not None and used_axes:
        boxes = [ax.get_position() for ax in used_axes]
        x1 = max(b.x1 for b in boxes)
        y0 = min(b.y0 for b in boxes)
        y1 = max(b.y1 for b in boxes)
        pad = 0.015
        cbar_w = 0.025
        cax = fig.add_axes([min(x1 + pad, 0.97 - cbar_w), y0, cbar_w, y1 - y0])
        cb = fig.colorbar(mappable, cax=cax)
        cb.set_label(color_label)
    fig.savefig(outpath, dpi=200)
    plt.close(fig)


def _plot_recon(
    outpath: Path,
    lambda_rest: np.ndarray,
    flux: np.ndarray,
    err: np.ndarray,
    recon: np.ndarray,
    model_mfr: np.ndarray | None,
    weight: np.ndarray,
    composite: np.ndarray | None,
    flux_label: str,
    noise_label: str,
    line_wavelengths_aa: np.ndarray | None,
    line_labels: list[str] | None,
    title: str,
) -> None:
    dx = float(np.nanmedian(np.diff(lambda_rest)))

    def _spans(mask: np.ndarray) -> list[tuple[float, float]]:
        spans: list[tuple[float, float]] = []
        if mask.size == 0:
            return spans
        i = 0
        while i < mask.size:
            if not mask[i]:
                i += 1
                continue
            j = i
            while (j + 1) < mask.size and mask[j + 1]:
                j += 1
            start = float(lambda_rest[i] - dx / 2.0)
            end = float(lambda_rest[j] + dx / 2.0)
            spans.append((start, end))
            i = j + 1
        return spans

    fig, (ax, axn) = plt.subplots(
        2,
        1,
        figsize=(11, 7.5),
        sharex=True,
        gridspec_kw={"height_ratios": [3.0, 1.0]},
    )

    masked = weight <= 0
    first = True
    for start, end in _spans(masked):
        label = "Masked" if first else None
        ax.axvspan(start, end, color="0.85", alpha=0.7, zorder=0, linewidth=0, label=label)
        axn.axvspan(start, end, color="0.85", alpha=0.7, zorder=0, linewidth=0)
        first = False

    if (line_wavelengths_aa is not None) and (line_labels is not None) and len(line_labels) > 0:
        xmin, xmax = float(lambda_rest[0]), float(lambda_rest[-1])
        in_range = (line_wavelengths_aa >= xmin) & (line_wavelengths_aa <= xmax)
        xs = line_wavelengths_aa[in_range]
        labels = [lab for lab, ok in zip(line_labels, in_range) if ok]
        for k, (x, lab) in enumerate(zip(xs, labels)):
            ax.axvline(float(x), color="0.45", ls="--", lw=1.0, alpha=0.55, zorder=1)
            axn.axvline(float(x), color="0.45", ls="--", lw=1.0, alpha=0.55, zorder=1)
            yfrac = 0.98 - 0.06 * (k % 5)
            ax.text(
                float(x),
                yfrac,
                lab,
                transform=ax.get_xaxis_transform(),
                rotation=90,
                va="top",
                ha="center",
                fontsize=8,
                color="0.25",
                clip_on=True,
            )

    ax.plot(lambda_rest, flux, color="0.25", lw=1.0, label="Observed")
    ax.plot(lambda_rest, recon, color="#d95f02", lw=1.0, label="Reconstruction")
    if model_mfr is not None:
        ax.plot(lambda_rest, model_mfr, color="#377eb8", lw=1.4, alpha=0.95, label="LATIS continuum (model_mfr)")
    if composite is not None:
        wscale = (lambda_rest > 1300.0) & (lambda_rest < 1500.0)
        good_scale = wscale & (weight > 0) & np.isfinite(flux) & np.isfinite(composite)
        if np.count_nonzero(good_scale) >= 5:
            scale = float(np.nanmedian(flux[good_scale] / composite[good_scale]))
            if not np.isfinite(scale):
                scale = 1.0
        else:
            scale = 1.0
        ax.plot(lambda_rest, composite * scale, color="k", lw=1.0, ls="--", alpha=0.8, label="Composite (scaled)")
    ax.fill_between(lambda_rest, flux - err, flux + err, color="0.35", alpha=0.10, linewidth=0, label="1σ (obs)")

    # Noise properties on a secondary y-axis.
    axr = ax.twinx()
    err_plot = np.where(np.isfinite(err), err, np.nan).astype(np.float32)
    axr.plot(lambda_rest, err_plot, color="#1b9e77", lw=1.2, ls="--", alpha=0.9, label="1σ error")
    axr.set_ylabel(noise_label)
    good_err = np.isfinite(err_plot) & (err_plot > 0)
    if np.any(good_err):
        ymax = float(np.nanpercentile(err_plot[good_err], 99.0) * 1.2)
        axr.set_ylim(0.0, max(0.1, ymax))

    ax.set_title(title)
    ax.set_ylabel(flux_label)
    ax.set_ylim(-0.25, 1.5)
    ax.grid(True, alpha=0.25)
    # Merge legends across the two y-axes.
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = axr.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=9)

    # Residuals in units of sigma are the easiest way to see if we're truly matching noise.
    resid = np.full_like(flux, np.nan, dtype=np.float32)
    good = (weight > 0) & np.isfinite(flux) & np.isfinite(recon) & np.isfinite(err) & (err > 0)
    resid[good] = (flux[good] - recon[good]) / err[good]

    axn.axhline(0.0, color="0.5", lw=1.0)
    axn.plot(lambda_rest, resid, color="0.25", lw=1.0, label="(obs - recon)/σ")
    axn.set_ylabel(r"Residual [$\sigma$]")
    axn.set_xlabel(r"Rest wavelength [$\AA$]")
    axn.set_ylim(-2.5, 2.5)
    axn.grid(True, alpha=0.25)
    axn.legend(loc="upper right", fontsize=9)

    fig.tight_layout()
    fig.savefig(outpath, dpi=200)
    plt.close(fig)


def main() -> int:
    p = argparse.ArgumentParser(description="Train and visualize a SpenderQ-like masking AE on LATIS LBG spectra.")
    p.add_argument("--datadir", type=Path, default=Path("latis_v1.0"))
    p.add_argument("--outdir", type=Path, default=Path("agent_examples/spenderjax_lbg"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-spectra", type=int, default=512)
    p.add_argument(
        "--qso-exclude-file",
        type=Path,
        default=Path("QSO.txt"),
        help="Optional text file of object IDs to exclude as mis-labeled QSOs (default: QSO.txt; also tries QSO).",
    )
    p.add_argument(
        "--no-qso-exclude",
        action="store_true",
        help="Disable the custom QSO exclusion list.",
    )

    p.add_argument("--iters", type=int, default=4)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--latent-dim", type=int, default=10)
    p.add_argument(
        "--random-mask-frac",
        type=float,
        default=0.1,
        help="Randomly mask this fraction of pixels each epoch (regularization); not shown in plots.",
    )
    p.add_argument("--smooth-lambda", type=float, default=1e-3)
    p.add_argument("--similarity-lambda", type=float, default=0.0)
    p.add_argument("--variance-lambda", type=float, default=0.0)
    p.add_argument("--covariance-lambda", type=float, default=0.0)

    p.add_argument("--mask-emission-lines", action="store_true")
    p.add_argument("--emission-lines-path", type=Path, default=Path("data/emission-lines.txt"))
    p.add_argument("--emission-half-width-aa", type=float, default=10.0)
    p.add_argument("--emission-good-only", action="store_true")

    p.add_argument("--c-lyb", type=float, default=MaskingConfig.c_lyb)
    p.add_argument("--c-lya", type=float, default=MaskingConfig.c_lya)
    p.add_argument("--c-red", type=float, default=MaskingConfig.c_red)
    p.add_argument("--plot-absolute", action="store_true", help="Plot flux/error in microJy (unnormalized).")
    p.add_argument("--n-random-plots", type=int, default=10, help="Number of random spectra to plot per iteration.")
    p.add_argument("--annotate-lines", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--lines-path", type=Path, default=Path("data/emission-lines.txt"))
    p.add_argument("--lines-good-only", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--make-latent-plots", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--write-final-reconstructions",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Write final reconstructions/latents for all spectra to outdir/final_reconstructions/.",
    )
    p.add_argument(
        "--write-final-plots",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Write a PNG for every spectrum to outdir/final_reconstructions/plots/ (can be thousands of files).",
    )
    p.add_argument(
        "--final-plots-max",
        type=int,
        default=0,
        help="Max number of final plots to write (0 means all).",
    )

    args = p.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    # Record exactly how this run was invoked, so it can be reproduced later.
    (args.outdir / "config.json").write_text(
        json.dumps(
            {"argv": sys.argv, "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}},
            indent=2,
        )
    )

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

    (args.outdir / "history.json").write_text(json.dumps(result.history, indent=2))

    lambda_rest = np.asarray(dataset.lambda_rest_aa)
    flux_norm = np.asarray(dataset.flux)
    err_norm = np.asarray(dataset.err)
    model_mfr_norm = np.asarray(dataset.model_mfr)
    norm = np.asarray(dataset.norm).astype(np.float32)
    weight = np.asarray(result.final_weight)
    z = jnp.asarray(dataset.z, dtype=jnp.float32)

    # Composite spectrum from the full sample (observed), using the original valid-pixel mask.
    w0 = np.asarray(dataset.weight, dtype=np.float32)
    num = np.nansum(np.where(w0 > 0, flux_norm, np.nan), axis=0)
    den = np.sum(w0 > 0, axis=0).astype(np.float32)
    composite = np.full_like(lambda_rest, np.nan, dtype=np.float32)
    good = den > 0
    composite[good] = (num[good] / den[good]).astype(np.float32)

    if args.plot_absolute:
        flux = (flux_norm * norm[:, None]).astype(np.float32)
        err = (err_norm * norm[:, None]).astype(np.float32)
        model_mfr = (model_mfr_norm * norm[:, None]).astype(np.float32)
        # Composite in microJy (average of de-normalized spectra).
        num_abs = np.nansum(np.where(w0 > 0, flux, np.nan), axis=0)
        composite_abs = np.full_like(lambda_rest, np.nan, dtype=np.float32)
        composite_abs[good] = (num_abs[good] / den[good]).astype(np.float32)
        composite_to_plot = composite_abs
        flux_label = r"$f_{\nu}$ [$\mu$Jy]"
        noise_label = r"1$\sigma$ [$\mu$Jy]"
    else:
        flux = flux_norm
        err = err_norm
        model_mfr = model_mfr_norm
        composite_to_plot = composite
        flux_label = r"Normalized $f_{\nu}$"
        noise_label = r"1$\sigma$ (normalized)"

    if args.annotate_lines:
        lines = load_emission_lines(args.lines_path)
        if args.lines_good_only:
            lines = [ln for ln in lines if ln.status == 0]
        line_wavelengths_aa = np.asarray([ln.wavelength_aa for ln in lines], dtype=np.float32)
        line_labels = [ln.label for ln in lines]
    else:
        line_wavelengths_aa = None
        line_labels = None

    # Reconstruct all spectra.
    from spenderjax_lbg.model import MlpAutoencoder

    model = MlpAutoencoder(nlam=flux_norm.shape[1], latent_dim=train_cfg.latent_dim, hidden=train_cfg.hidden)
    recon = []
    flux_base = np.nan_to_num(flux_norm, nan=0.0, posinf=0.0, neginf=0.0)
    for i0 in range(0, len(dataset.names), 256):
        sl = slice(i0, min(len(dataset.names), i0 + 256))
        flux_in = np.where(weight[sl] > 0, flux_base[sl], 0.0).astype(np.float32)
        r, _ = model.apply({"params": result.state.params}, jnp.asarray(flux_in), z[sl])
        recon.append(np.asarray(r))
    recon = np.concatenate(recon, axis=0)
    if args.plot_absolute:
        recon = (recon * norm[:, None]).astype(np.float32)

    # Pick best/worst/random by continuum S/N in 1300-1500A (post-final masking weights).
    wcont = (lambda_rest > 1300.0) & (lambda_rest < 1500.0)
    snr0 = np.array(
        [_median_snr(flux_norm[i], err_norm[i], np.asarray(dataset.weight[i]), wcont) for i in range(len(dataset.names))],
        dtype=np.float32,
    )
    finite = np.isfinite(snr0)
    if np.count_nonzero(finite) < 3:
        raise RuntimeError("Too few finite-SNR spectra to choose best/worst/random.")

    idxs = np.where(finite)[0]
    best = int(idxs[np.argmax(snr0[finite])])
    worst = int(idxs[np.argmin(snr0[finite])])
    rng = np.random.default_rng(args.seed)
    pool = idxs[(idxs != best) & (idxs != worst)]
    rand = int(rng.choice(pool))

    picks = [("best", best), ("worst", worst), ("random", rand)]

    # Ten additional random spectra written under outdir/randoms/
    random_dir = args.outdir / "randoms"
    random_dir.mkdir(parents=True, exist_ok=True)
    n_rand = int(max(0, args.n_random_plots))
    if n_rand > 0:
        n_pick = min(n_rand, len(pool))
        rand_idxs = rng.choice(pool, size=n_pick, replace=False)
        random_picks = [(f"rand{j:02d}", int(i)) for j, i in enumerate(rand_idxs)]
        (random_dir / "names.txt").write_text("\n".join([f"{tag}\t{dataset.names[i]}" for tag, i in random_picks]) + "\n")
    else:
        random_picks = []

    # Plot after each iteration (uses per-iter checkpoints and the weights used for training that iteration).
    for it in range(args.iters):
        ckpt_path = args.outdir / f"checkpoint_iter{it}.npy"
        w_path = args.outdir / f"weights_train_iter{it}.npy"
        if (not ckpt_path.exists()) or (not w_path.exists()):
            continue

        ckpt = np.load(ckpt_path, allow_pickle=True).item()
        params = ckpt["params"]
        w_it = np.load(w_path)

        recon_it = []
        for i0 in range(0, len(dataset.names), 256):
            sl = slice(i0, min(len(dataset.names), i0 + 256))
            flux_in = np.where(w_it[sl] > 0, flux_base[sl], 0.0).astype(np.float32)
            r, _ = model.apply({"params": params}, jnp.asarray(flux_in), z[sl])
            recon_it.append(np.asarray(r))
        recon_it = np.concatenate(recon_it, axis=0)
        if args.plot_absolute:
            recon_it = (recon_it * norm[:, None]).astype(np.float32)

        for tag, i in picks:
            name = dataset.names[i]
            snr_i = _median_snr(flux_norm[i], err_norm[i], w_it[i], wcont)
            title = f"iter {it:02d} {tag}: {name}  z={float(dataset.z[i]):.4f}  S/N={snr_i:.2f}"
            _plot_recon(
                args.outdir / f"reconstruction_{tag}_iter{it:02d}.png",
                lambda_rest,
                flux[i],
                err[i],
                recon_it[i],
                model_mfr[i],
                w_it[i],
                composite_to_plot,
                flux_label,
                noise_label,
                line_wavelengths_aa,
                line_labels,
                title,
            )

        for tag, i in random_picks:
            name = dataset.names[i]
            snr_i = _median_snr(flux_norm[i], err_norm[i], w_it[i], wcont)
            title = f"iter {it:02d} {tag}: {name}  z={float(dataset.z[i]):.4f}  S/N={snr_i:.2f}"
            _plot_recon(
                random_dir / f"reconstruction_{tag}_iter{it:02d}.png",
                lambda_rest,
                flux[i],
                err[i],
                recon_it[i],
                model_mfr[i],
                w_it[i],
                composite_to_plot,
                flux_label,
                noise_label,
                line_wavelengths_aa,
                line_labels,
                title,
            )

    # Write final reconstructions for all spectra.
    final_it = args.iters - 1
    if args.write_final_reconstructions:
        ckpt_path = args.outdir / f"checkpoint_iter{final_it}.npy"
        w_path = args.outdir / f"weights_train_iter{final_it}.npy"
        if ckpt_path.exists() and w_path.exists():
            ckpt = np.load(ckpt_path, allow_pickle=True).item()
            params = ckpt["params"]
            w_it = np.load(w_path).astype(np.float32)

            recon_final = []
            latent_final = []
            for i0 in range(0, len(dataset.names), 256):
                sl = slice(i0, min(len(dataset.names), i0 + 256))
                flux_in = np.where(w_it[sl] > 0, flux_base[sl], 0.0).astype(np.float32)
                r, lat = model.apply({"params": params}, jnp.asarray(flux_in), z[sl])
                recon_final.append(np.asarray(r))
                latent_final.append(np.asarray(lat))
            recon_final = np.concatenate(recon_final, axis=0).astype(np.float32)
            latent_final = np.concatenate(latent_final, axis=0).astype(np.float32)

            out_recon_dir = args.outdir / "final_reconstructions"
            out_recon_dir.mkdir(parents=True, exist_ok=True)

            payload = {
                "names": np.asarray(dataset.names),
                "z": np.asarray(dataset.z, dtype=np.float32),
                "lambda_rest_aa": np.asarray(dataset.lambda_rest_aa, dtype=np.float32),
                "norm_microjy": norm,
                "weights_used": w_it.astype(np.float32),
                "recon_flux_norm": recon_final,
                "latent": latent_final,
            }

            if args.plot_absolute:
                payload["recon_flux_microjy"] = (recon_final * norm[:, None]).astype(np.float32)

            np.savez_compressed(out_recon_dir / "reconstructions.npz", **payload)
            (out_recon_dir / "README.txt").write_text(
                "reconstructions.npz contains recon_flux_norm (and recon_flux_microjy if --plot-absolute), "
                "latent, lambda_rest_aa, names, z, weights_used, norm_microjy.\n"
            )

            if args.write_final_plots:
                plots_dir = out_recon_dir / "plots"
                plots_dir.mkdir(parents=True, exist_ok=True)

                recon_plot = recon_final
                if args.plot_absolute:
                    recon_plot = (recon_final * norm[:, None]).astype(np.float32)

                n_total = len(dataset.names)
                n_max = int(args.final_plots_max)
                n_plot = n_total if n_max <= 0 else min(n_total, n_max)

                for i in range(n_plot):
                    name = str(dataset.names[i])
                    snr_i = _median_snr(flux_norm[i], err_norm[i], w_it[i], wcont)
                    title = f"final: {name}  z={float(dataset.z[i]):.4f}  S/N={snr_i:.2f}"
                    _plot_recon(
                        plots_dir / f"{name}.png",
                        lambda_rest,
                        flux[i],
                        err[i],
                        recon_plot[i],
                        model_mfr[i],
                        w_it[i],
                        composite_to_plot,
                        flux_label,
                        noise_label,
                        line_wavelengths_aa,
                        line_labels,
                        title,
                    )

    # Latent-space overview plots (final iteration).
    if args.make_latent_plots:
        ckpt_path = args.outdir / f"checkpoint_iter{final_it}.npy"
        w_path = args.outdir / f"weights_train_iter{final_it}.npy"
        if ckpt_path.exists() and w_path.exists():
            ckpt = np.load(ckpt_path, allow_pickle=True).item()
            params = ckpt["params"]
            w_it = np.load(w_path).astype(np.float32)

            latent_all = []
            for i0 in range(0, len(dataset.names), 256):
                sl = slice(i0, min(len(dataset.names), i0 + 256))
                flux_in = np.where(w_it[sl] > 0, flux_base[sl], 0.0).astype(np.float32)
                _, lat = model.apply({"params": params}, jnp.asarray(flux_in), z[sl])
                latent_all.append(np.asarray(lat))
            latent_all = np.concatenate(latent_all, axis=0)

            _plot_latent_pairs(
                args.outdir / "latent_pairs_by_snr.png",
                latent_all,
                snr0,
                title="Latent pairs (colored by S/N)",
                color_label="S/N (1300–1500Å)",
                cmap="viridis",
            )
            _plot_latent_pairs(
                args.outdir / "latent_pairs_by_redshift.png",
                latent_all,
                np.asarray(dataset.z),
                title="Latent pairs (colored by redshift)",
                color_label="z",
                cmap="plasma",
            )

    # Keep the legacy filenames pointing at the final iteration output.
    for tag, i in picks:
        src = args.outdir / f"reconstruction_{tag}_iter{final_it:02d}.png"
        dst = args.outdir / f"reconstruction_{tag}.png"
        if src.exists():
            dst.write_bytes(src.read_bytes())

    print(f"Wrote: {args.outdir / 'history.json'}")
    print(f"Wrote: {args.outdir / 'reconstruction_best.png'}")
    print(f"Wrote: {args.outdir / 'reconstruction_worst.png'}")
    print(f"Wrote: {args.outdir / 'reconstruction_random.png'}")
    if args.make_latent_plots:
        print(f"Wrote: {args.outdir / 'latent_pairs_by_snr.png'}")
        print(f"Wrote: {args.outdir / 'latent_pairs_by_redshift.png'}")
    if args.write_final_reconstructions:
        print(f"Wrote: {args.outdir / 'final_reconstructions' / 'reconstructions.npz'}")
        if args.write_final_plots:
            print(f"Wrote: {args.outdir / 'final_reconstructions' / 'plots'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
