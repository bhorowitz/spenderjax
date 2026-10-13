# Recovery Analysis

(Some of this might be out of date in terms of file formats, not checked as of the October commit)

Single-command full pipeline (SpenderJAX fit → synthetic injections → train/apply classifier → CCDF/dN/dX):

```bash
recovery/run_full_latis_pipeline.sh
```

Use a config file override:

```bash
recovery/run_full_latis_pipeline.sh --config recovery/full_pipeline_config.example.env
```

Enable optional LATIS injection-recovery:

```bash
recovery/run_full_latis_pipeline.sh --config recovery/full_pipeline_config.example.env --with-injection-recovery
```

Initial analysis entry point:

```bash
/Users/bhorowitz/apm/jax-apm/.venv/bin/python recovery/run_initial_lbg_recovery.py --outdir recovery/plots
```

This run:
- uses LBG-only LATIS sample (`~isqso`, `~isstar`, `z>2`, `~badredux`)
- excludes names listed in `QSO.txt`
- applies a high-purity starting threshold (`--score-thresh 10`, tunable)
- starts with `--min-low-width-aa 10` (tunable)
- writes all plots and related outputs to `recovery/plots/`

Synthetic DLA injection dataset (next phase):

```bash
/Users/bhorowitz/apm/jax-apm/.venv/bin/python recovery/run_synthetic_dla_injections.py --outdir recovery/plots --add-forest-lines --edge-buffer-aa 10
```

This writes:
- `recovery/plots/synthetic_dla_injections.npz`
- `recovery/plots/synthetic_dla_injections_summary.json`
- QA plots for injected `logNHI`, `z_abs`, mean transmission templates, and example spectra.

Build windowed training tensors:

```bash
/Users/bhorowitz/apm/jax-apm/.venv/bin/python recovery/build_window_dataset.py --injections-npz recovery/plots/synthetic_dla_injections.npz --outdir recovery/plots/window_classifier
```

Train first JAX window classifier:

```bash
/Users/bhorowitz/apm/jax-apm/.venv/bin/python recovery/train_window_classifier.py --dataset-npz recovery/plots/window_classifier/window_dataset.npz --outdir recovery/plots/window_classifier --epochs 12 --batch-size 256 --learning-rate 3e-4
```

Evaluate spectrum-level synthetic recovery + requested diagnostic plots:

```bash
/Users/bhorowitz/apm/jax-apm/.venv/bin/python recovery/evaluate_synthetic_classifier.py --injections-npz recovery/plots/synthetic_dla_injections.npz --model-params-npy recovery/plots/window_classifier_forestbuf/window_classifier_params.npy --model-summary-json recovery/plots/window_classifier_forestbuf/window_classifier_summary.json --outdir recovery/plots/window_classifier_forestbuf --fit-edge-buffer-aa 10
```

Model-mfr synthetic training/eval + LATIS application:

```bash
/Users/bhorowitz/apm/jax-apm/.venv/bin/python recovery/run_synthetic_dla_injections.py --outdir recovery/plots/model_mfr_forestbuf --continuum-mode model_mfr --add-forest-lines --edge-buffer-aa 10
/Users/bhorowitz/apm/jax-apm/.venv/bin/python recovery/build_window_dataset.py --injections-npz recovery/plots/model_mfr_forestbuf/synthetic_dla_injections.npz --outdir recovery/plots/window_classifier_model_mfr_forestbuf
/Users/bhorowitz/apm/jax-apm/.venv/bin/python recovery/train_window_classifier.py --dataset-npz recovery/plots/window_classifier_model_mfr_forestbuf/window_dataset.npz --outdir recovery/plots/window_classifier_model_mfr_forestbuf --epochs 12 --batch-size 256 --learning-rate 3e-4
/Users/bhorowitz/apm/jax-apm/.venv/bin/python recovery/evaluate_synthetic_classifier.py --injections-npz recovery/plots/model_mfr_forestbuf/synthetic_dla_injections.npz --model-params-npy recovery/plots/window_classifier_model_mfr_forestbuf/window_classifier_params.npy --model-summary-json recovery/plots/window_classifier_model_mfr_forestbuf/window_classifier_summary.json --outdir recovery/plots/window_classifier_model_mfr_forestbuf --fit-edge-buffer-aa 10
/Users/bhorowitz/apm/jax-apm/.venv/bin/python recovery/apply_window_classifier_latis.py --model-params-npy recovery/plots/window_classifier_model_mfr_forestbuf/window_classifier_params.npy --model-summary-json recovery/plots/window_classifier_model_mfr_forestbuf/window_classifier_summary.json --outdir recovery/plots/latis_model_mfr_forestbuf --fit-edge-buffer-aa 10 --lya-peak-buffer-aa 30 --threshold 0.8 --spender-recon-npz examples/lbg_6/final_reconstructions/reconstructions.npz
/Users/bhorowitz/apm/jax-apm/.venv/bin/python recovery/apply_window_classifier_latis.py --model-params-npy recovery/plots/window_classifier_forestbuf/window_classifier_params.npy --model-summary-json recovery/plots/window_classifier_forestbuf/window_classifier_summary.json --outdir recovery/plots/latis_spender_forestbuf --fit-edge-buffer-aa 10 --lya-peak-buffer-aa 30 --threshold 0.8 --spender-recon-npz examples/lbg_6/final_reconstructions/reconstructions.npz
/Users/bhorowitz/apm/jax-apm/.venv/bin/python recovery/compare_latis_candidate_lists.py --model-csv recovery/plots/latis_model_mfr_forestbuf/latis_classifier_all_metrics.csv --spender-csv recovery/plots/latis_spender_forestbuf/latis_classifier_all_metrics.csv --outdir recovery/plots/latis_model_vs_spender_compare --topk 300
/Users/bhorowitz/apm/jax-apm/.venv/bin/python recovery/infer_dla_ccdf_dndx.py --inference-npz recovery/plots/latis_model_mfr_forestbuf/latis_classifier_inference.npz --latis-summary-json recovery/plots/latis_model_mfr_forestbuf/latis_classifier_summary.json --outdir recovery/plots/latis_model_mfr_forestbuf
/Users/bhorowitz/apm/jax-apm/.venv/bin/python recovery/infer_dla_ccdf_dndx.py --inference-npz recovery/plots/latis_spender_forestbuf/latis_classifier_inference.npz --latis-summary-json recovery/plots/latis_spender_forestbuf/latis_classifier_summary.json --outdir recovery/plots/latis_spender_forestbuf
/Users/bhorowitz/apm/jax-apm/.venv/bin/python recovery/run_latis_injection_recovery.py --model-params-npy recovery/plots/window_classifier_model_mfr_forestbuf/window_classifier_params.npy --model-summary-json recovery/plots/window_classifier_model_mfr_forestbuf/window_classifier_summary.json --outdir recovery/plots/latis_model_mfr_forestbuf/injection_recovery --threshold 0.8 --fit-edge-buffer-aa 10 --lya-peak-buffer-aa 30 --n-injections-per-spectrum 1 --z-bins "2.0-2.17,2.17-2.55,2.33-2.50,2.5-2.67,2.67-2.83,2.83-3.0"
/Users/bhorowitz/apm/jax-apm/.venv/bin/python recovery/run_latis_injection_recovery.py --model-params-npy recovery/plots/window_classifier_forestbuf/window_classifier_params.npy --model-summary-json recovery/plots/window_classifier_forestbuf/window_classifier_summary.json --outdir recovery/plots/latis_spender_forestbuf/injection_recovery --threshold 0.8 --fit-edge-buffer-aa 10 --lya-peak-buffer-aa 30 --n-injections-per-spectrum 1 --z-bins "2.0-2.17,2.17-2.55,2.33-2.50,2.5-2.67,2.67-2.83,2.83-3.0"
```

`apply_window_classifier_latis.py` writes full-spectrum candidate plots in an `examples/lbg_6`-like style:
- top panel: observed spectrum, `model_mfr`, optional Spender reconstruction, and best-fit DLA profile
- middle panel: residuals `(obs-model_mfr)/sigma`, `(obs-spender)/sigma`, and `(obs-DLA fit)/sigma`
- bottom panel: local transmission profile around the best-fit DLA center
- excludes fit centers near Lyα via `--lya-peak-buffer-aa` (recommended `30`)
- overlays predicted DLA-metal positions (dotted) on the main+residual panels

`infer_dla_ccdf_dndx.py` now also writes redshift-binned outputs using absorber bins
`2.0-2.17, 2.17-2.55, 2.33-2.50, 2.5-2.67, 2.67-2.83, 2.83-3.0` by default (override with `--z-bins`).
