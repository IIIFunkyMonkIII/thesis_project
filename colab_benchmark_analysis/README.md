# Colab Benchmark Analysis

This folder contains a reproducible analysis pass for the Colab benchmark runs
under `benchmark_runs/colab_benchmarks`.

Run the full table and figure generation:

```bash
.venv/bin/python -m colab_benchmark_analysis.analyze_colab_benchmarks
```

Run tables only:

```bash
.venv/bin/python -m colab_benchmark_analysis.analyze_colab_benchmarks --no-plots
```

For interactive inspection and iteration, open:

```text
colab_benchmark_analysis/colab_benchmark_analysis.ipynb
```

By default the script reads `benchmark_runs/colab_benchmarks` and writes to
`colab_benchmark_analysis/outputs`.

## Output Tables

- `tables/trials_enriched.csv`: one row per trial with original benchmark
  metrics plus trace-derived metrics.
- `tables/condition_summary.csv`: condition-level aggregate table for thesis
  reporting.
- `tables/lever_effects.csv`: grouped lever effects and deltas versus a
  reference level within each benchmark.
- `tables/rescue_response_summary.csv`: altitude-rescue behavior by condition.
- `tables/data_completeness.csv`: expected/found trial counts and missing metric
  file flags.
- `tables/trace_rows.csv`: one row per logged time step for aggregate and
  representative trace plots.

## New Metrics

Controller output variability:

- `fz_cmd_mean`, `fz_cmd_std`, `fz_cmd_range`
- `fz_total_variation`: sum of absolute step-to-step `f_z_cmd` changes
- `fz_step_variability`: mean absolute step-to-step `f_z_cmd` change
- `torque_cmd_norm_mean`, `torque_cmd_norm_std`, `torque_cmd_norm_max`
- `torque_total_variation`: step-to-step variation of torque command vectors
- `command_sign_flip_rate`: adjacent sign-change rate across torque channels

Altitude rescue response:

- An urgent climb step is defined as `target_z - p_z > 0.05 m` and
  `v_z < -0.05 m/s`.
- `urgent_climb_step_count`
- `urgent_climb_fraction`
- `urgent_fz_increase_rate`: urgent steps where `f_z_cmd` increased by more
  than `0.05 N` from the previous step
- `urgent_fz_wrong_way_rate`: urgent steps where `f_z_cmd` decreased by more
  than `0.05 N`
- `urgent_fz_above_hover_rate`: urgent steps where `f_z_cmd > 5.0 N`
- `urgent_fz_delta_mean`
- `urgent_first_response_lag_steps`

Response-shape diagnostics:

- `response_altitude_deficit_slope`
- `response_downward_velocity_slope`
- `response_slope_sign_ok`

These regression metrics are diagnostic only. They are useful for asking whether
the controller generally commanded more thrust when altitude deficit and
downward velocity increased.
