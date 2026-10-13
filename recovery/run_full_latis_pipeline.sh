#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

PYTHON_BIN="/Users/bhorowitz/apm/jax-apm/.venv/bin/python"
DATADIR="latis_v1.0"
QSO_EXCLUDE_FILE="QSO.txt"
OUT_ROOT="recovery/plots"
RUN_NAME="full_latis_model_mfr"
SEED=0
DRY_RUN=0

RUN_SPENDER_FIT=1
SPENDER_OUTDIR=""
SPENDER_RECON_NPZ=""
SPENDER_MAX_SPECTRA=100000
SPENDER_ITERS=4
SPENDER_EPOCHS=6
SPENDER_BATCH_SIZE=64
SPENDER_LR=3e-4
SPENDER_LATENT_DIM=10
SPENDER_N_RANDOM_PLOTS=10
SPENDER_WRITE_FINAL_PLOTS=0

CONTINUUM_MODE="model_mfr"
INJ_N_SAMPLES=12000
INJ_POSITIVE_FRAC=0.5
INJ_LLS_FRAC=0.05
INJ_NOISE_SCALE=1.01
INJ_EDGE_BUFFER_AA=10.0
INJ_B_KMS=30.0
INJ_ADD_FOREST_LINES=1
INJ_FOREST_DENSITY_PER_100AA=200.0
INJ_FOREST_Z_GAMMA=2.0
INJ_FOREST_LOGNHI_MIN=12.5
INJ_FOREST_LOGNHI_MAX=18.0
INJ_FOREST_LOGNHI_SLOPE=0.55
INJ_FOREST_B_MIN=12.0
INJ_FOREST_B_MAX=55.0
INJ_FOREST_B_MEDIAN=28.0
INJ_FOREST_B_SCATTER_LN=0.25

WINDOW_SIZE=257
WINDOW_N_POS=20000
WINDOW_N_NEG=20000
WINDOW_POS_JITTER_PIX=10
WINDOW_NEG_EXCLUSION_PIX=60
WINDOW_HARD_NEG_FRAC=0.1
WINDOW_HARD_NEG_MIN_PIX=25
WINDOW_HARD_NEG_MAX_PIX=35
WINDOW_SOFT_SIGMA_PIX=4.0
WINDOW_SOFT_FLOOR=0.2
WINDOW_MIN_VALID_FRAC=0.8

TRAIN_EPOCHS=50
TRAIN_BATCH_SIZE=256
TRAIN_LEARNING_RATE=3e-4
TRAIN_WEIGHT_DECAY=1e-4
TRAIN_DROPOUT=0.1
TRAIN_VAL_FRAC=0.2
TRAIN_LAMBDA_OFFSET=1.0
TRAIN_LAMBDA_LOGNHI=0.5
TRAIN_PLOT_VALIDATION_N=100
TRAIN_PLOT_VALIDATION_SEED=123
TRAIN_PLOT_B_KMS=30.0

EVAL_FIT_EDGE_BUFFER_AA=10.0
EVAL_MIN_VALID_FRAC=0.8
EVAL_BATCH_SIZE=1024

APPLY_THRESHOLD=0.8
APPLY_FIT_EDGE_BUFFER_AA=10.0
APPLY_LYA_PEAK_BUFFER_AA=30.0
APPLY_SCAN_STRIDE_PIX=2
APPLY_NMS_SEPARATION_AA=12.0
APPLY_BATCH_SIZE=1024
APPLY_TOPN=300
APPLY_PLOT_N=500
APPLY_MIN_VALID_FRAC=0.8
APPLY_DISABLE_QUALITY_FILTER=0
APPLY_DISABLE_FIT_REFINE=0
APPLY_B_KMS=30.0

CCDF_MIN_LOGNHI=20.3
CCDF_MAX_LOGNHI=22.2
CCDF_N_GRID=120
CCDF_WEIGHT_MODE="binary"
CCDF_Z_BINS="2.0-2.17,2.17-2.33,2.33-2.50,2.5-2.67,2.67-2.83,2.83-3.0"

RUN_LATIS_INJECTION_RECOVERY=0
LATIS_INJREC_OUTDIR=""
LATIS_INJREC_THRESHOLD=0.8
LATIS_INJREC_N_INJ_PER_SPEC=1
LATIS_INJREC_CENTER_TOL_AA=8.0
LATIS_INJREC_MAX_SPECTRA=0

CONFIG_FILE=""

usage() {
  cat <<'EOF'
Usage:
  recovery/run_full_latis_pipeline.sh [--config path/to/config.env] [--dry-run] [--skip-spender-fit] [--with-injection-recovery]

Config:
  - All options are plain bash variables at the top of this script.
  - Optionally provide --config FILE where FILE is a bash env-style file with variable assignments.
  - Command-line flags are applied after config loading.
EOF
}

run_cmd() {
  local label="$1"
  shift
  echo ""
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] ${label}"
  printf '  %q' "$@"
  echo ""
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    return 0
  fi
  "$@"
}

ARGS=("$@")
for ((i=0; i<${#ARGS[@]}; i++)); do
  if [[ "${ARGS[$i]}" == "--config" ]]; then
    if (( i + 1 >= ${#ARGS[@]} )); then
      echo "Missing value after --config" >&2
      exit 2
    fi
    CONFIG_FILE="${ARGS[$((i+1))]}"
    break
  fi
done

if [[ -n "${CONFIG_FILE}" ]]; then
  if [[ ! -f "${CONFIG_FILE}" ]]; then
    echo "Config file not found: ${CONFIG_FILE}" >&2
    exit 2
  fi
  source "${CONFIG_FILE}"
fi

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --skip-spender-fit)
      RUN_SPENDER_FIT=0
      shift
      ;;
    --with-injection-recovery)
      RUN_LATIS_INJECTION_RECOVERY=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage
      exit 2
      ;;
  esac
done

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Python interpreter not executable: ${PYTHON_BIN}" >&2
  exit 2
fi

PIPELINE_OUTDIR="${OUT_ROOT}/${RUN_NAME}"
if [[ -z "${SPENDER_OUTDIR}" ]]; then
  SPENDER_OUTDIR="${PIPELINE_OUTDIR}/spenderjax_fit"
fi
if [[ -z "${SPENDER_RECON_NPZ}" ]]; then
  SPENDER_RECON_NPZ="${SPENDER_OUTDIR}/final_reconstructions/reconstructions.npz"
fi
SYNTH_OUTDIR="${PIPELINE_OUTDIR}/synthetic_${CONTINUUM_MODE}"
WINDOW_OUTDIR="${PIPELINE_OUTDIR}/window_classifier_${CONTINUUM_MODE}"
LATIS_OUTDIR="${PIPELINE_OUTDIR}/latis_${CONTINUUM_MODE}"
if [[ -z "${LATIS_INJREC_OUTDIR}" ]]; then
  LATIS_INJREC_OUTDIR="${LATIS_OUTDIR}/injection_recovery"
fi

mkdir -p "${PIPELINE_OUTDIR}" "${SYNTH_OUTDIR}" "${WINDOW_OUTDIR}" "${LATIS_OUTDIR}"

if [[ "${RUN_SPENDER_FIT}" -eq 1 ]]; then
  spender_cmd=(
    "${PYTHON_BIN}" -m spenderjax_lbg.train_lbg
    --datadir "${DATADIR}"
    --outdir "${SPENDER_OUTDIR}"
    --seed "${SEED}"
    --max-spectra "${SPENDER_MAX_SPECTRA}"
    --qso-exclude-file "${QSO_EXCLUDE_FILE}"
    --iters "${SPENDER_ITERS}"
    --epochs "${SPENDER_EPOCHS}"
    --batch-size "${SPENDER_BATCH_SIZE}"
    --lr "${SPENDER_LR}"
    --latent-dim "${SPENDER_LATENT_DIM}"
    --n-random-plots "${SPENDER_N_RANDOM_PLOTS}"
    --write-final-reconstructions
  )
  if [[ "${SPENDER_WRITE_FINAL_PLOTS}" -eq 1 ]]; then
    spender_cmd+=(--write-final-plots)
  else
    spender_cmd+=(--no-write-final-plots)
  fi
  run_cmd "Step 1/8: SpenderJAX fit + reconstructions" "${spender_cmd[@]}"
fi

if [[ "${CONTINUUM_MODE}" == "spenderjax" && ! -f "${SPENDER_RECON_NPZ}" ]]; then
  echo "Missing spender reconstructions required for continuum_mode=spenderjax: ${SPENDER_RECON_NPZ}" >&2
  exit 2
fi

inj_cmd=(
  "${PYTHON_BIN}" recovery/run_synthetic_dla_injections.py
  --datadir "${DATADIR}"
  --outdir "${SYNTH_OUTDIR}"
  --seed "${SEED}"
  --qso-exclude-file "${QSO_EXCLUDE_FILE}"
  --continuum-mode "${CONTINUUM_MODE}"
  --n-samples "${INJ_N_SAMPLES}"
  --positive-frac "${INJ_POSITIVE_FRAC}"
  --lls-frac "${INJ_LLS_FRAC}"
  --noise-scale "${INJ_NOISE_SCALE}"
  --edge-buffer-aa "${INJ_EDGE_BUFFER_AA}"
  --b-kms "${INJ_B_KMS}"
  --forest-line-density-per-100aa "${INJ_FOREST_DENSITY_PER_100AA}"
  --forest-line-z-gamma "${INJ_FOREST_Z_GAMMA}"
  --forest-line-lognhi-min "${INJ_FOREST_LOGNHI_MIN}"
  --forest-line-lognhi-max "${INJ_FOREST_LOGNHI_MAX}"
  --forest-line-lognhi-slope "${INJ_FOREST_LOGNHI_SLOPE}"
  --forest-line-b-kms-min "${INJ_FOREST_B_MIN}"
  --forest-line-b-kms-max "${INJ_FOREST_B_MAX}"
  --forest-line-b-kms-median "${INJ_FOREST_B_MEDIAN}"
  --forest-line-b-kms-scatter-ln "${INJ_FOREST_B_SCATTER_LN}"
)
if [[ "${CONTINUUM_MODE}" == "spenderjax" ]]; then
  inj_cmd+=(--spender-recon-npz "${SPENDER_RECON_NPZ}")
fi
if [[ "${INJ_ADD_FOREST_LINES}" -eq 1 ]]; then
  inj_cmd+=(--add-forest-lines)
else
  inj_cmd+=(--no-add-forest-lines)
fi
run_cmd "Step 2/8: Synthetic spectra + DLA/forest injection" "${inj_cmd[@]}"

build_cmd=(
  "${PYTHON_BIN}" recovery/build_window_dataset.py
  --injections-npz "${SYNTH_OUTDIR}/synthetic_dla_injections.npz"
  --outdir "${WINDOW_OUTDIR}"
  --seed "${SEED}"
  --window-size "${WINDOW_SIZE}"
  --n-pos-windows "${WINDOW_N_POS}"
  --n-neg-windows "${WINDOW_N_NEG}"
  --positive-center-jitter-pix "${WINDOW_POS_JITTER_PIX}"
  --negative-exclusion-pix "${WINDOW_NEG_EXCLUSION_PIX}"
  --hard-negative-frac "${WINDOW_HARD_NEG_FRAC}"
  --hard-negative-min-pix "${WINDOW_HARD_NEG_MIN_PIX}"
  --hard-negative-max-pix "${WINDOW_HARD_NEG_MAX_PIX}"
  --soft-positive-sigma-pix "${WINDOW_SOFT_SIGMA_PIX}"
  --soft-positive-floor "${WINDOW_SOFT_FLOOR}"
  --min-valid-frac "${WINDOW_MIN_VALID_FRAC}"
)
run_cmd "Step 3/8: Build windowed training dataset" "${build_cmd[@]}"

train_cmd=(
  "${PYTHON_BIN}" recovery/train_window_classifier.py
  --dataset-npz "${WINDOW_OUTDIR}/window_dataset.npz"
  --injections-npz "${SYNTH_OUTDIR}/synthetic_dla_injections.npz"
  --outdir "${WINDOW_OUTDIR}"
  --seed "${SEED}"
  --epochs "${TRAIN_EPOCHS}"
  --batch-size "${TRAIN_BATCH_SIZE}"
  --learning-rate "${TRAIN_LEARNING_RATE}"
  --weight-decay "${TRAIN_WEIGHT_DECAY}"
  --dropout-rate "${TRAIN_DROPOUT}"
  --val-frac "${TRAIN_VAL_FRAC}"
  --lambda-offset "${TRAIN_LAMBDA_OFFSET}"
  --lambda-lognhi "${TRAIN_LAMBDA_LOGNHI}"
  --plot-validation-n "${TRAIN_PLOT_VALIDATION_N}"
  --plot-validation-seed "${TRAIN_PLOT_VALIDATION_SEED}"
  --plot-b-kms "${TRAIN_PLOT_B_KMS}"
)
run_cmd "Step 4/8: Train window classifier" "${train_cmd[@]}"

eval_cmd=(
  "${PYTHON_BIN}" recovery/evaluate_synthetic_classifier.py
  --injections-npz "${SYNTH_OUTDIR}/synthetic_dla_injections.npz"
  --model-params-npy "${WINDOW_OUTDIR}/window_classifier_params.npy"
  --model-summary-json "${WINDOW_OUTDIR}/window_classifier_summary.json"
  --outdir "${WINDOW_OUTDIR}"
  --fit-edge-buffer-aa "${EVAL_FIT_EDGE_BUFFER_AA}"
  --min-valid-frac "${EVAL_MIN_VALID_FRAC}"
  --batch-size "${EVAL_BATCH_SIZE}"
)
run_cmd "Step 5/8: Synthetic recovery evaluation" "${eval_cmd[@]}"

apply_cmd=(
  "${PYTHON_BIN}" recovery/apply_window_classifier_latis.py
  --datadir "${DATADIR}"
  --qso-exclude-file "${QSO_EXCLUDE_FILE}"
  --model-params-npy "${WINDOW_OUTDIR}/window_classifier_params.npy"
  --model-summary-json "${WINDOW_OUTDIR}/window_classifier_summary.json"
  --outdir "${LATIS_OUTDIR}"
  --window-size "${WINDOW_SIZE}"
  --threshold "${APPLY_THRESHOLD}"
  --fit-edge-buffer-aa "${APPLY_FIT_EDGE_BUFFER_AA}"
  --lya-peak-buffer-aa "${APPLY_LYA_PEAK_BUFFER_AA}"
  --scan-stride-pix "${APPLY_SCAN_STRIDE_PIX}"
  --nms-separation-aa "${APPLY_NMS_SEPARATION_AA}"
  --batch-size "${APPLY_BATCH_SIZE}"
  --min-valid-frac "${APPLY_MIN_VALID_FRAC}"
  --b-kms "${APPLY_B_KMS}"
  --topn "${APPLY_TOPN}"
  --plot-n "${APPLY_PLOT_N}"
)
if [[ -f "${SPENDER_RECON_NPZ}" ]]; then
  apply_cmd+=(--spender-recon-npz "${SPENDER_RECON_NPZ}")
fi
if [[ "${APPLY_DISABLE_QUALITY_FILTER}" -eq 1 ]]; then
  apply_cmd+=(--disable-quality-filter)
fi
if [[ "${APPLY_DISABLE_FIT_REFINE}" -eq 1 ]]; then
  apply_cmd+=(--disable-fit-refine)
fi
run_cmd "Step 6/8: Apply classifier to LATIS + catalog/plots" "${apply_cmd[@]}"

infer_cmd=(
  "${PYTHON_BIN}" recovery/infer_dla_ccdf_dndx.py
  --inference-npz "${LATIS_OUTDIR}/latis_classifier_inference.npz"
  --latis-summary-json "${LATIS_OUTDIR}/latis_classifier_summary.json"
  --synthetic-eval-summary-json "${WINDOW_OUTDIR}/synthetic_classifier_eval_summary.json"
  --outdir "${LATIS_OUTDIR}"
  --threshold "${APPLY_THRESHOLD}"
  --min-lognhi "${CCDF_MIN_LOGNHI}"
  --max-lognhi "${CCDF_MAX_LOGNHI}"
  --n-grid "${CCDF_N_GRID}"
  --fit-edge-buffer-aa "${APPLY_FIT_EDGE_BUFFER_AA}"
  --lya-peak-buffer-aa "${APPLY_LYA_PEAK_BUFFER_AA}"
  --weight-mode "${CCDF_WEIGHT_MODE}"
  --z-bins "${CCDF_Z_BINS}"
)
run_cmd "Step 7/8: Infer CCDF and dN/dX" "${infer_cmd[@]}"

if [[ "${RUN_LATIS_INJECTION_RECOVERY}" -eq 1 ]]; then
  mkdir -p "${LATIS_INJREC_OUTDIR}"
  injrec_cmd=(
    "${PYTHON_BIN}" recovery/run_latis_injection_recovery.py
    --datadir "${DATADIR}"
    --qso-exclude-file "${QSO_EXCLUDE_FILE}"
    --model-params-npy "${WINDOW_OUTDIR}/window_classifier_params.npy"
    --model-summary-json "${WINDOW_OUTDIR}/window_classifier_summary.json"
    --outdir "${LATIS_INJREC_OUTDIR}"
    --threshold "${LATIS_INJREC_THRESHOLD}"
    --window-size "${WINDOW_SIZE}"
    --fit-edge-buffer-aa "${APPLY_FIT_EDGE_BUFFER_AA}"
    --lya-peak-buffer-aa "${APPLY_LYA_PEAK_BUFFER_AA}"
    --batch-size "${APPLY_BATCH_SIZE}"
    --n-injections-per-spectrum "${LATIS_INJREC_N_INJ_PER_SPEC}"
    --center-tol-aa "${LATIS_INJREC_CENTER_TOL_AA}"
    --max-spectra "${LATIS_INJREC_MAX_SPECTRA}"
    --z-bins "${CCDF_Z_BINS}"
    --seed "${SEED}"
  )
  run_cmd "Step 8/8: Optional LATIS injection-recovery test" "${injrec_cmd[@]}"
else
  echo ""
  echo "Step 8/8 skipped: set RUN_LATIS_INJECTION_RECOVERY=1 or pass --with-injection-recovery."
fi

echo ""
echo "Done."
echo "Pipeline root: ${PIPELINE_OUTDIR}"
echo "LATIS catalog + plots: ${LATIS_OUTDIR}"
echo "CCDF/dN/dX outputs: ${LATIS_OUTDIR}/inferred_dla_ccdf_dndx.csv and ${LATIS_OUTDIR}/inferred_dla_ccdf_dndx_summary.json"
