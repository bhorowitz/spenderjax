"""Plot the effect of each latent variable on the decoded spectrum.

Sweeps one latent dimension at a time between extreme percentiles of the
training-set latent distribution, holding the others at their median and the
redshift conditioning at the sample median.

Usage:
    python -m spenderjax_lbg.plot_latent_variations --rundir examples/lbg_4 \
        --baseline zero --residual --residual-ref stack

Requires <rundir>/final_reconstructions/reconstructions.npz and
<rundir>/checkpoint_iter*.npy, as written by spenderjax_lbg.train_lbg.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np


def decode(params: dict, latent: jnp.ndarray, z: jnp.ndarray) -> jnp.ndarray:
    """Run the decoder half of MlpAutoencoder on (latent, z)."""
    n_dense = len([k for k in params if k.startswith("Dense_")])
    # Encoder is len(hidden) + 1 layers; decoder is the remaining ones.
    n_dec = (n_dense - 1) // 2 + 1
    dec_keys = [f"Dense_{i}" for i in range(n_dense - n_dec, n_dense)]

    h = jnp.concatenate([latent, z[:, None]], axis=1).astype(jnp.float32)
    for i, k in enumerate(dec_keys):
        h = h @ jnp.asarray(params[k]["kernel"]) + jnp.asarray(params[k]["bias"])
        if i < len(dec_keys) - 1:
            h = jax.nn.gelu(h)  # same tanh approximation as flax.linen.gelu
    return h


def _latest_checkpoint(rundir: Path) -> Path:
    ckpts = sorted(rundir.glob("checkpoint_iter*.npy"), key=lambda p: int(p.stem.split("iter")[-1]))
    if not ckpts:
        raise FileNotFoundError(f"no checkpoint_iter*.npy in {rundir}")
    return ckpts[-1]


def main(argv: list[str] | None = None) -> int:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rundir", type=Path, default=Path("examples/lbg_4"))
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--n-steps", type=int, default=7, help="number of values swept per latent dim")
    p.add_argument("--lo-pct", type=float, default=5.0)
    p.add_argument("--hi-pct", type=float, default=95.0)
    p.add_argument("--z", type=float, default=None, help="conditioning redshift (default: sample median)")
    p.add_argument(
        "--baseline",
        choices=("median", "zero"),
        default="median",
        help="value held by the latents that are not being swept",
    )
    p.add_argument(
        "--residual",
        action="store_true",
        help="plot flux minus a mean spectrum, isolating each latent's contribution",
    )
    p.add_argument(
        "--residual-ref",
        choices=("baseline", "stack"),
        default="baseline",
        help=(
            "what to subtract in --residual mode: the decoded baseline-latent spectrum "
            "at the same z, or the stacked mean of all sample reconstructions"
        ),
    )
    p.add_argument("--lam-min", type=float, default=950.0)
    p.add_argument("--lam-max", type=float, default=1700.0)
    args = p.parse_args(argv)

    rundir = args.rundir
    if args.out is None:
        suffix = "_zero" if args.baseline == "zero" else ""
        if args.residual:
            suffix += "_residual" + ("_stack" if args.residual_ref == "stack" else "")
        out = Path("agent_examples") / f"{rundir.name}_latent_variations{suffix}.png"
    else:
        out = args.out

    npz = np.load(rundir / "final_reconstructions" / "reconstructions.npz", allow_pickle=True)
    latent = jnp.asarray(npz["latent"], dtype=jnp.float32)
    lam = np.asarray(npz["lambda_rest_aa"], dtype=np.float32)
    z_all = jnp.asarray(npz["z"], dtype=jnp.float32)

    ckpt_path = args.checkpoint or _latest_checkpoint(rundir)
    ckpt = np.load(ckpt_path, allow_pickle=True).item()
    params = ckpt["params"]

    z_fix = float(jnp.median(z_all)) if args.z is None else float(args.z)
    if args.baseline == "zero":
        base_lat = jnp.zeros(latent.shape[1], dtype=jnp.float32)
        base_label = "all latents = 0"
    else:
        base_lat = jnp.median(latent, axis=0)
        base_label = "median latent"
    lo = np.asarray(jnp.percentile(latent, args.lo_pct, axis=0))
    hi = np.asarray(jnp.percentile(latent, args.hi_pct, axis=0))
    d = latent.shape[1]

    sel = (lam >= args.lam_min) & (lam <= args.lam_max)

    base = np.asarray(decode(params, base_lat[None, :], jnp.array([z_fix], dtype=jnp.float32))[0])
    stack_mean = np.asarray(jnp.mean(jnp.asarray(npz["recon_flux_norm"], dtype=jnp.float32), axis=0))

    if args.residual:
        ref = stack_mean if args.residual_ref == "stack" else base
        ref_label = "stacked mean" if args.residual_ref == "stack" else base_label
    else:
        ref = np.zeros_like(base)
        ref_label = base_label

    # In residual mode, prepend a panel showing the mean spectrum that was removed.
    n_panels = d + (1 if args.residual else 0)
    off = 1 if args.residual else 0

    ncol = 2
    nrow = int(np.ceil(n_panels / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(6.2 * ncol, 3.4 * nrow), sharex=True)
    axes = np.atleast_1d(axes).ravel()

    cmap = plt.get_cmap("coolwarm")
    values_per_dim = np.linspace(0.0, 1.0, args.n_steps)

    if args.residual:
        ax0 = axes[0]
        ax0.plot(lam[sel], stack_mean[sel], color="0.35", lw=1.2, label="stacked mean of recons")
        ax0.plot(lam[sel], base[sel], color="k", lw=1.2, ls="--", label=base_label)
        ax0.set_title(f"mean spectrum removed below: {ref_label}", fontsize=10)
        ax0.axvline(1215.67, color="0.6", lw=0.8, ls=":")
        ax0.set_ylabel("normalized flux")
        ax0.legend(fontsize=7, loc="upper left", frameon=False)

    for k in range(d):
        ax = axes[k + off]
        grid = lo[k] + values_per_dim * (hi[k] - lo[k])
        lat_batch = jnp.repeat(base_lat[None, :], args.n_steps, axis=0).at[:, k].set(grid)
        recon = np.asarray(decode(params, lat_batch, jnp.full(args.n_steps, z_fix, dtype=jnp.float32)))

        for j in range(args.n_steps):
            ax.plot(
                lam[sel],
                (recon[j] - ref)[sel],
                color=cmap(values_per_dim[j]),
                lw=1.1,
                label=f"{grid[j]:+.2f}" if j in (0, args.n_steps - 1) else None,
            )
        if args.residual:
            ax.axhline(0.0, color="k", lw=1.0, ls="--")
        else:
            ax.plot(lam[sel], base[sel], color="k", lw=1.2, ls="--", label=base_label)

        ax.set_title(
            f"latent {k}: {lo[k]:+.2f} → {hi[k]:+.2f}  "
            f"(p{args.lo_pct:g}–p{args.hi_pct:g})",
            fontsize=10,
        )
        ax.axvline(1215.67, color="0.6", lw=0.8, ls=":")
        ax.set_ylabel(r"$\Delta$ flux" if args.residual else "normalized flux")
        ax.legend(fontsize=7, loc="upper left", frameon=False)

    for k in range(n_panels, len(axes)):
        axes[k].set_visible(False)
    # Label the bottom-most visible panel of each column.
    for k in range(n_panels):
        if k + ncol >= n_panels:
            axes[k].set_xlabel(r"rest wavelength [$\AA$]")
            axes[k].tick_params(labelbottom=True)

    title = (
        f"Latent-space variations ({rundir.name}, z = {z_fix:.2f}, others held at "
        f"{'zero' if args.baseline == 'zero' else 'median'})"
    )
    if args.residual:
        title += f" — residual vs. {ref_label}"
    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"Wrote: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
