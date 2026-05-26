# Final Project Package
## Contents

- `project/`: core simulator, controllers, missions, scoring, and benchmarking
  modules.
- `benchmark_runs/colab_benchmarks/`: cleaned Google Colab benchmark outputs,
  grouped by experiment type.
- `colab_benchmark_analysis/`: reproducible analysis scripts, notebook, and
  generated CSV tables under `outputs/tables`.
- `requirements.txt`: runtime and analysis dependencies, with test-only
  dependencies removed.

## Reproduce The Colab Analysis

From this folder:

```bash
python -m colab_benchmark_analysis.analyze_colab_benchmarks --no-plots
```

The command reads `benchmark_runs/colab_benchmarks` and writes tables to
`colab_benchmark_analysis/outputs/tables`.

For notebook-based review, open:

```text
colab_benchmark_analysis/colab_benchmark_analysis.ipynb
```
