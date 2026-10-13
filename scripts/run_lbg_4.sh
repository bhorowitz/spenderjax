#!/usr/bin/env bash
# Reproduce the lbg_4 run and its latent-variation plot.
#
# Settings were recovered from examples/lbg_4/checkpoint_iter9.npy (train_cfg, mask_cfg)
# and verified against the saved outputs:
#   - 3829 spectra in the same order  -> full sample (--max-spectra above N) with NO QSO exclusion
#   - weights_train_iter0 == raw data weights -> NO emission-line masking
#   - reconstructions.npz has recon_flux_microjy -> --plot-absolute was on
#
# Usage: scripts/run_lbg_4.sh [DATADIR] [OUTDIR]
set -euo pipefail

DATADIR="${1:-latis_v1.0}"
OUTDIR="${2:-agent_examples/lbg_4}"
PYTHON_BIN="${PYTHON_BIN:-python}"

"${PYTHON_BIN}" -m spenderjax_lbg.train_lbg \
  --datadir "${DATADIR}" \
  --outdir "${OUTDIR}" \
  --seed 0 \
  --max-spectra 100000 \
  --no-qso-exclude \
  --iters 10 \
  --epochs 20 \
  --batch-size 64 \
  --lr 3e-4 \
  --latent-dim 4 \
  --random-mask-frac 0.2 \
  --smooth-lambda 1.0 \
  --similarity-lambda 0.1 \
  --variance-lambda 0.1 \
  --covariance-lambda 0.1 \
  --c-lyb 1.5 \
  --c-lya 1.5 \
  --c-red 2.5 \
  --plot-absolute

"${PYTHON_BIN}" -m spenderjax_lbg.plot_latent_variations \
  --rundir "${OUTDIR}" \
  --baseline zero \
  --residual \
  --residual-ref stack \
  --out "${OUTDIR}/latent_variations_residual_stack.png"
