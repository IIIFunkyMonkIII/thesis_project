from __future__ import annotations

from pathlib import Path

from project.benchmarking.aggregation import (
    BenchmarkAggregationResult,
    BenchmarkAggregator,
)
from project.benchmarking.metrics import BenchmarkMetricsResult, MetricExtractor
from project.benchmarking.runner import BenchmarkRunResult, BenchmarkRunner
from project.benchmarking.spec import BenchmarkSpec


def run_and_summarize_benchmark(
    spec: BenchmarkSpec,
    output_root: str | Path = "benchmark_runs",
    *,
    record_videos: bool = False,
) -> tuple[BenchmarkRunResult, BenchmarkMetricsResult, BenchmarkAggregationResult]:
    runner = BenchmarkRunner(
        output_root=output_root,
        record_videos=record_videos,
    )
    run_result = runner.run_benchmark(spec)

    metrics_result = MetricExtractor().extract_benchmark(run_result)
    aggregation_result = BenchmarkAggregator().aggregate_benchmark(metrics_result)

    return run_result, metrics_result, aggregation_result
