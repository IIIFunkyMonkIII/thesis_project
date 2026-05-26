from __future__ import annotations

from dataclasses import dataclass
import csv
import json
from pathlib import Path
import re
from typing import Any

from project.benchmarking.aggregation import BenchmarkAggregationResult
from project.benchmarking.metrics import BenchmarkMetricsResult
from project.benchmarking.runner import BenchmarkRunResult
from project.benchmarking.spec import BenchmarkSpec
from project.benchmarking.workflow import run_and_summarize_benchmark

_SUITE_NUMBER_PATTERN = re.compile(r"^suite_(\d+)(?:_|$)")


@dataclass(frozen=True)
class BenchmarkSuiteCase:
    name: str
    spec: BenchmarkSpec


@dataclass(frozen=True)
class BenchmarkSuiteCaseResult:
    name: str
    spec: BenchmarkSpec
    run_result: BenchmarkRunResult
    metrics_result: BenchmarkMetricsResult
    aggregation_result: BenchmarkAggregationResult


@dataclass(frozen=True)
class BenchmarkSuiteResult:
    output_root: str
    suite_number: int
    suite_name: str
    suite_dir: str
    benchmarks_root: str
    case_results: list[BenchmarkSuiteCaseResult]


class BenchmarkSuiteRunner:
    def __init__(
        self,
        output_root: str | Path = "benchmark_runs",
        *,
        record_videos: bool = False,
    ):
        self.output_root = Path(output_root)
        self.record_videos = record_videos

    def _next_suite_number(self) -> int:
        self.output_root.mkdir(parents=True, exist_ok=True)

        max_parsed_number = 0
        for path in self.output_root.iterdir():
            if not path.is_dir() or not path.name.startswith("suite_"):
                continue
            match = _SUITE_NUMBER_PATTERN.match(path.name)
            if match is None:
                continue
            max_parsed_number = max(max_parsed_number, int(match.group(1)))

        return max_parsed_number + 1

    @staticmethod
    def _slugify_suite_name(name: str) -> str:
        slug = re.sub(r"[^a-zA-Z0-9]+", "_", name.strip()).strip("_").lower()
        return slug or "benchmark_suite"

    def _persist_suite_manifest(
        self,
        suite_dir: Path,
        *,
        suite_number: int,
        suite_name: str,
        benchmarks_root: Path,
        case_results: list[BenchmarkSuiteCaseResult],
    ) -> None:
        payload = {
            "suite_number": suite_number,
            "suite_name": suite_name,
            "suite_dir": str(suite_dir),
            "benchmarks_root": str(benchmarks_root),
            "case_count": len(case_results),
            "cases": [
                {
                    "name": result.name,
                    "benchmark_number": result.run_result.benchmark_number,
                    "benchmark_id": result.run_result.benchmark_id,
                    "output_dir": result.run_result.output_dir,
                    "summary_csv_path": result.aggregation_result.summary_csv_path,
                }
                for result in case_results
            ],
        }
        with (suite_dir / "suite_manifest.json").open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)

    def _persist_suite_cases_csv(
        self,
        suite_dir: Path,
        case_results: list[BenchmarkSuiteCaseResult],
    ) -> None:
        rows = [
            {
                "case_name": result.name,
                "benchmark_number": result.run_result.benchmark_number,
                "benchmark_id": result.run_result.benchmark_id,
                "benchmark_name": result.run_result.executions[0].benchmark_name
                if result.run_result.executions
                else result.spec.name,
                "output_dir": result.run_result.output_dir,
                "summary_csv_path": result.aggregation_result.summary_csv_path,
            }
            for result in case_results
        ]

        path = suite_dir / "cases.csv"
        if not rows:
            with path.open("w", encoding="utf-8", newline="") as handle:
                handle.write("")
            return

        fieldnames = list(rows[0].keys())
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    def run_suite(
        self,
        cases: list[BenchmarkSuiteCase],
        *,
        suite_name: str = "benchmark_suite",
    ) -> BenchmarkSuiteResult:
        suite_number = self._next_suite_number()
        suite_dir = (
            self.output_root
            / f"suite_{suite_number:04d}_{self._slugify_suite_name(suite_name)}"
        )
        suite_dir.mkdir(parents=True, exist_ok=True)
        benchmarks_root = suite_dir / "benchmarks"
        benchmarks_root.mkdir(parents=True, exist_ok=True)

        case_results: list[BenchmarkSuiteCaseResult] = []

        for case in cases:
            run_result, metrics_result, aggregation_result = run_and_summarize_benchmark(
                case.spec,
                output_root=benchmarks_root,
                record_videos=self.record_videos,
            )
            case_results.append(
                BenchmarkSuiteCaseResult(
                    name=case.name,
                    spec=case.spec,
                    run_result=run_result,
                    metrics_result=metrics_result,
                    aggregation_result=aggregation_result,
                ),
            )

        self._persist_suite_manifest(
            suite_dir,
            suite_number=suite_number,
            suite_name=suite_name,
            benchmarks_root=benchmarks_root,
            case_results=case_results,
        )
        self._persist_suite_cases_csv(suite_dir, case_results)

        return BenchmarkSuiteResult(
            output_root=str(self.output_root),
            suite_number=suite_number,
            suite_name=suite_name,
            suite_dir=str(suite_dir),
            benchmarks_root=str(benchmarks_root),
            case_results=case_results,
        )
