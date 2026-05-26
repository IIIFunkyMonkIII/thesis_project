# Colab Benchmark Results

This folder contains the cleaned Google Colab benchmark outputs used by the
analysis notebook and scripts. Each benchmark run folder is self-contained:

- `spec.json`: benchmark definition
- `manifest.json`: run metadata
- `executions.csv` / `executions.json`: one row per attempted trial
- `trial_metrics.csv` / `trial_metrics.json`: trial-level metrics
- `results/`: full per-trial JSON logs
- `index.csv`: original run index, when the Colab export included one

## Layout

- `constant_thrust/hover_thrust_sweep`: non-LLM hover thrust baseline sweep.
- `smoke/qwen25_3b_7b_72b_smoke`: Qwen 2.5 smoke run across 3B, 7B, and 72B models.
- `smoke/qwen25_72b_smoke`: follow-up 72B smoke run.
- `model_sweeps/broad_model_sweep_2026_05_10`: initial broad model comparison.
- `model_sweeps/broad_model_sweep_additional_2026_05_14`: additional broad model comparison.
- `lever_sweeps/core_lever_sweep_temp0`: core prompt/action/context lever sweep at temperature 0.
- `lever_sweeps/core_lever_sweep_temp0p3`: core lever sweep at temperature 0.3.
- `lever_sweeps/llama_no_thrust_hint_history_sweep`: Llama no-thrust-hint history comparison.
- `release_sweeps/focused_7b_models_initial_2026_05_10`: initial focused 7B release sweep.
- `release_sweeps/focused_7b_models_full_2026_05_11`: fuller focused 7B release sweep.
- `release_sweeps/focused_7b_models_expanded_2026_05_14`: expanded focused 7B release sweep.
- `release_sweeps/qwen_14b_release_sweep_2026_05_14`: 14B release sweep.
- `metadata/`: Colab environment and model metadata.

All result paths in the summary CSV/JSON files are relative to their benchmark
run folder, for example `results/trial_90d85c13a38f.json`.
