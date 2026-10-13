# spenderjax

A JAX/Flax port of the SpenderQ-style iterative-masking autoencoder,
applied to Lyman-break galaxy (LBG) spectra from LATIS. The autoencoder learns a low-dimensional latent
description of the intrinsic LBG continuum while iteratively masking absorption it can't reproduce.
`recovery/` builds a DLA finder on top of those reconstructions (see [recovery/README.md](recovery/README.md)).

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Run every command below from the repository root, so that `spenderjax_lbg` is importable and the default
relative paths (`latis_v1.0/`, `QSO.txt`, `data/emission-lines.txt`) resolve.

### Data

The LATIS DR1 data release is **not** included in this repo; download it separately and unpack it to
`latis_v1.0/` (or pass `--datadir`). Training reads two files from it:

- `latis_v1.0/latis_zspec.fits`: redshifts and the `isqso` / `isstar` / `badredux` flags
- `latis_v1.0/latis_spectra.fits`: observed-frame flux, error, and the LATIS `model_mfr` continuum

The LBG sample is `z > 2 & ~isqso & ~isstar & ~badredux`. Spectra are shifted to the rest frame on a
950–1700 Å grid with 0.5 Å spacing, and each is normalized by its median flux over 1300–1500 Å.

### Auxiliary files (included)

- [`QSO.txt`](QSO.txt): 27 objects that the LATIS catalog labels as LBGs but that are actually QSOs.
  `train_lbg` excludes these **by default**. If the file is missing, the loader silently skips the exclusion,
  so check that it's present. Use `--no-qso-exclude` to keep them in the sample.
- [`data/emission-lines.txt`](data/emission-lines.txt): rest-frame UV emission lines (wavelengths in nm,
  with a status bitmask). Used to label lines on the reconstruction plots and, with `--mask-emission-lines`,
  to zero the training weights within `--emission-half-width-aa` of each line.

## Training

The entry point is `spenderjax_lbg/train_lbg.py`. It trains the model, writes diagnostic plots, and saves
the final latents and reconstructions.

```bash
python -m spenderjax_lbg.train_lbg \
  --datadir latis_v1.0 \
  --outdir agent_examples/my_run \
  --max-spectra 512 --iters 4 --epochs 6 --latent-dim 10
```

How a run works: each *iteration* trains for `--epochs` on the current pixel weights. Pixels where the
reconstruction lies significantly above the data are then flagged as absorption and masked for the next
iteration. The masking threshold is set separately for three wavelength ranges: below Lyβ (`--c-lyb`),
between Lyβ and Lyα (`--c-lya`), and redward of Lyα (`--c-red`).

Key options:

| Flag | Meaning |
|---|---|
| `--max-spectra N` | Randomly subsample N spectra (default 512). Set it above the sample size (~3800) to use every spectrum in catalog order. |
| `--iters`, `--epochs` | Number of masking iterations, and training epochs per iteration |
| `--latent-dim` | Size of the latent space |
| `--random-mask-frac` | Fraction of pixels randomly dropped in each batch, as regularization |
| `--smooth-lambda` | Weight of the smoothness penalty on reconstructions |
| `--similarity-lambda`, `--variance-lambda`, `--covariance-lambda` | Latent-space regularizers: preserve pairwise flux distances, and VICReg-style variance and decorrelation terms |
| `--c-lyb`, `--c-lya`, `--c-red` | Absorption-masking thresholds for each wavelength range (in units of the binned error) |
| `--mask-emission-lines` (`--emission-good-only`, `--emission-half-width-aa`) | Exclude emission-line pixels from training |
| `--no-qso-exclude` | Keep the objects listed in `QSO.txt` |
| `--plot-absolute` | Plot in µJy, and also save `recon_flux_microjy` |

### Outputs (in `--outdir`)

- `config.json`: the exact command line and resolved arguments
- `checkpoint_iter{i}.npy`: model parameters plus `train_cfg` / `mask_cfg` after each iteration
- `weights_train_iter{i}.npy` / `weights_iter{i}.npy`: pixel weights before and after each iteration's masking
- `history.json`: per-epoch losses
- `final_reconstructions/reconstructions.npz`: `latent`, `recon_flux_norm`, `z`, `names`,
  `lambda_rest_aa`, `weights_used`, `norm_microjy`
- `reconstruction_{best,worst,random}*.png`, `latent_pairs_by_{snr,redshift}.png`

## Latent-variation plots

`spenderjax_lbg/plot_latent_variations.py` decodes sweeps through the latent space to show what each latent
dimension does to the spectrum. It varies one latent at a time from its 5th to its 95th percentile, holds
the others fixed, and conditions on the sample's median redshift. It needs only `--rundir`'s
`final_reconstructions/reconstructions.npz` and its latest checkpoint.

```bash
python -m spenderjax_lbg.plot_latent_variations --rundir agent_examples/my_run \
  --baseline zero --residual --residual-ref stack
```

- `--baseline {median,zero}`: the value held by the latents that aren't being swept
- `--residual`: plot Δflux relative to a mean spectrum, which shows only what each latent contributes
- `--residual-ref {baseline,stack}`: subtract either the decoded baseline spectrum or the stacked mean of
  all reconstructions

For lbg_4, the all-zero latent decodes to almost exactly the stacked mean spectrum, so in this model the
latent dimensions encode variations around the mean LBG.

Plots are written to `agent_examples/` by default.

## Reproducing lbg_4

[`scripts/run_lbg_4.sh`](scripts/run_lbg_4.sh) re-runs the `lbg_4` model (4 latent dims, 10 iterations of
20 epochs, full sample) and makes its residual latent-variation plot:

```bash
PYTHON_BIN=python scripts/run_lbg_4.sh latis_v1.0 agent_examples/lbg_4
```

The original run predates `config.json`. Its settings were recovered from the saved checkpoint
(`train_cfg`, `mask_cfg`) and checked against its outputs:

- **QSO exclusion: off.** All 27 `QSO.txt` objects appear in lbg_4's 3829 spectra, and `QSO.txt` was
  created after the run. The script therefore passes `--no-qso-exclude`. The current default *does*
  exclude them, which gives 3802 spectra.
- **Emission-line masking: off. We were initially unsure about this setting,** because the checkpoint doesn't
  record it. It was resolved by checking that lbg_4's iteration-0 training weights are bit-identical to the
  raw data weights: with masking on, up to 364 pixels per spectrum around the emission lines would have been
  zeroed. If you want masking, add `--mask-emission-lines` (and probably `--emission-good-only`), but the
  result won't match lbg_4.
- **`--plot-absolute`: on.** The saved npz includes `recon_flux_microjy`.

Training isn't bit-for-bit deterministic across JAX versions and hardware, so expect a statistically
similar model rather than identical weights. The latent axes may also come out permuted or sign-flipped.
