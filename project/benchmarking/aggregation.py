from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import csv
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from project.benchmarking.metrics import BenchmarkMetricsResult, TrialMetrics

_GROUP_LEVEL_ORDER = {
    "benchmark": 0,
    "condition": 1,
    "mission": 2,
    "condition_mission": 3,
}

_GROUP_SPECS = (
    ("benchmark", ("controller_name",)),
    ("condition", ("controller_name", "condition_id")),
    ("mission", ("controller_name", "mission_id")),
    ("condition_mission", ("controller_name", "condition_id", "mission_id")),
)


def _sorted_counts(counter: Counter[str]) -> dict[str, int]:
    return {state: int(counter[state]) for state in sorted(counter)}


def _summarize_numeric(values: Sequence[float | int | None]) -> "NumericSummary":
    numeric_values = np.asarray(
        [float(value) for value in values if value is not None],
        dtype=float,
    )
    if numeric_values.size == 0:
        return NumericSummary(
            count=0,
            mean=None,
            std=None,
            ci95_low=None,
            ci95_high=None,
        )

    mean = float(np.mean(numeric_values))
    std = float(np.std(numeric_values))
    margin = float(1.96 * std / np.sqrt(numeric_values.size))
    return NumericSummary(
        count=int(numeric_values.size),
        mean=mean,
        std=std,
        ci95_low=mean - margin,
        ci95_high=mean + margin,
    )


def _require_constant(metrics: Sequence[TrialMetrics], attr_name: str) -> Any:
    first_value = getattr(metrics[0], attr_name)
    if any(getattr(metric, attr_name) != first_value for metric in metrics[1:]):
        raise ValueError(f'Expected "{attr_name}" to stay constant within a summary group.')
    return first_value


@dataclass(frozen=True)
class NumericSummary:
    count: int
    mean: float | None
    std: float | None
    ci95_low: float | None
    ci95_high: float | None

    def to_dict(self) -> dict[str, float | int | None]:
        return {
            "count": self.count,
            "mean": self.mean,
            "std": self.std,
            "ci95_low": self.ci95_low,
            "ci95_high": self.ci95_high,
        }

    def to_flat_dict(self, prefix: str) -> dict[str, float | int | None]:
        return {
            f"{prefix}_count": self.count,
            f"{prefix}_mean": self.mean,
            f"{prefix}_std": self.std,
            f"{prefix}_ci95_low": self.ci95_low,
            f"{prefix}_ci95_high": self.ci95_high,
        }


@dataclass(frozen=True)
class BenchmarkSummaryRow:
    benchmark_id: str
    benchmark_name: str
    controller_name: str
    group_level: str
    condition_id: str | None
    condition_name: str | None
    mission_id: str | None
    mission_name: str | None
    mission_type: str | None
    trial_count: int
    success_count: int
    failure_count: int
    success_rate: float
    success_rate_ci95_low: float
    success_rate_ci95_high: float
    score: NumericSummary
    duration: NumericSummary
    num_steps: NumericSummary
    final_distance_to_target: NumericSummary
    max_speed: NumericSummary
    mean_speed: NumericSummary
    active_command_fraction: NumericSummary
    terminal_state_counts: dict[str, int]
    failure_terminal_state_counts: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "benchmark_id": self.benchmark_id,
            "benchmark_name": self.benchmark_name,
            "controller_name": self.controller_name,
            "group_level": self.group_level,
            "condition_id": self.condition_id,
            "condition_name": self.condition_name,
            "mission_id": self.mission_id,
            "mission_name": self.mission_name,
            "mission_type": self.mission_type,
            "trial_count": self.trial_count,
            "success_count": self.success_count,
            "failure_count": self.failure_count,
            "success_rate": self.success_rate,
            "success_rate_ci95_low": self.success_rate_ci95_low,
            "success_rate_ci95_high": self.success_rate_ci95_high,
            "score": self.score.to_dict(),
            "duration": self.duration.to_dict(),
            "num_steps": self.num_steps.to_dict(),
            "final_distance_to_target": self.final_distance_to_target.to_dict(),
            "max_speed": self.max_speed.to_dict(),
            "mean_speed": self.mean_speed.to_dict(),
            "active_command_fraction": self.active_command_fraction.to_dict(),
            "terminal_state_counts": self.terminal_state_counts,
            "failure_terminal_state_counts": self.failure_terminal_state_counts,
        }

    def to_csv_dict(self, terminal_states: Sequence[str]) -> dict[str, float | int | str | None]:
        row = {
            "benchmark_id": self.benchmark_id,
            "benchmark_name": self.benchmark_name,
            "controller_name": self.controller_name,
            "group_level": self.group_level,
            "condition_id": self.condition_id,
            "condition_name": self.condition_name,
            "mission_id": self.mission_id,
            "mission_name": self.mission_name,
            "mission_type": self.mission_type,
            "trial_count": self.trial_count,
            "success_count": self.success_count,
            "failure_count": self.failure_count,
            "success_rate": self.success_rate,
            "success_rate_ci95_low": self.success_rate_ci95_low,
            "success_rate_ci95_high": self.success_rate_ci95_high,
        }
        row.update(self.score.to_flat_dict("score"))
        row.update(self.duration.to_flat_dict("duration"))
        row.update(self.num_steps.to_flat_dict("num_steps"))
        row.update(
            self.final_distance_to_target.to_flat_dict("final_distance_to_target"),
        )
        row.update(self.max_speed.to_flat_dict("max_speed"))
        row.update(self.mean_speed.to_flat_dict("mean_speed"))
        row.update(
            self.active_command_fraction.to_flat_dict("active_command_fraction"),
        )

        for terminal_state in terminal_states:
            row[f"terminal_state_count_{terminal_state}"] = self.terminal_state_counts.get(
                terminal_state,
                0,
            )
            row[
                f"failure_terminal_state_count_{terminal_state}"
            ] = self.failure_terminal_state_counts.get(terminal_state, 0)

        return row


@dataclass(frozen=True)
class BenchmarkAggregationResult:
    benchmark_id: str
    output_dir: str
    summary_json_path: str
    summary_csv_path: str
    summaries: list[BenchmarkSummaryRow]


class BenchmarkAggregator:
    def aggregate_benchmark(
        self,
        metrics_result: BenchmarkMetricsResult,
    ) -> BenchmarkAggregationResult:
        benchmark_dir = Path(metrics_result.output_dir)
        summary_json_path = (benchmark_dir / "summary.json").resolve()
        summary_csv_path = (benchmark_dir / "summary.csv").resolve()

        summaries = self.summarize_metrics(metrics_result.metrics)

        self._persist_json(summary_json_path, [summary.to_dict() for summary in summaries])
        self._persist_csv(summary_csv_path, summaries)

        return BenchmarkAggregationResult(
            benchmark_id=metrics_result.benchmark_id,
            output_dir=metrics_result.output_dir,
            summary_json_path=str(summary_json_path),
            summary_csv_path=str(summary_csv_path),
            summaries=summaries,
        )

    def summarize_metrics(
        self,
        metrics: Sequence[TrialMetrics],
    ) -> list[BenchmarkSummaryRow]:
        if len(metrics) == 0:
            return []

        summaries: list[BenchmarkSummaryRow] = []
        for group_level, key_fields in _GROUP_SPECS:
            grouped_metrics: dict[tuple[Any, ...], list[TrialMetrics]] = defaultdict(list)

            for metric in metrics:
                key = tuple(getattr(metric, field_name) for field_name in key_fields)
                grouped_metrics[key].append(metric)

            for group in grouped_metrics.values():
                summaries.append(self._summarize_group(group_level, group))

        return sorted(
            summaries,
            key=lambda summary: (
                _GROUP_LEVEL_ORDER.get(summary.group_level, 99),
                summary.controller_name,
                summary.condition_name or "",
                summary.mission_name or "",
            ),
        )

    def _summarize_group(
        self,
        group_level: str,
        metrics: Sequence[TrialMetrics],
    ) -> BenchmarkSummaryRow:
        if len(metrics) == 0:
            raise ValueError("Cannot summarize an empty benchmark metric group.")

        first_metric = metrics[0]
        success_summary = _summarize_numeric(
            [1.0 if metric.success else 0.0 for metric in metrics],
        )
        terminal_state_counts = Counter(metric.terminal_state for metric in metrics)
        failure_terminal_state_counts = Counter(
            metric.terminal_state
            for metric in metrics
            if not metric.success
        )

        success_rate = success_summary.mean or 0.0
        success_rate_ci95_low = min(1.0, max(0.0, success_summary.ci95_low or 0.0))
        success_rate_ci95_high = min(1.0, max(0.0, success_summary.ci95_high or 0.0))

        return BenchmarkSummaryRow(
            benchmark_id=_require_constant(metrics, "benchmark_id"),
            benchmark_name=_require_constant(metrics, "benchmark_name"),
            controller_name=_require_constant(metrics, "controller_name"),
            group_level=group_level,
            condition_id=(
                first_metric.condition_id
                if group_level in {"condition", "condition_mission"}
                else None
            ),
            condition_name=(
                first_metric.condition_name
                if group_level in {"condition", "condition_mission"}
                else None
            ),
            mission_id=(
                first_metric.mission_id
                if group_level in {"mission", "condition_mission"}
                else None
            ),
            mission_name=(
                first_metric.mission_name
                if group_level in {"mission", "condition_mission"}
                else None
            ),
            mission_type=(
                first_metric.mission_type
                if group_level in {"mission", "condition_mission"}
                else None
            ),
            trial_count=len(metrics),
            success_count=int(sum(metric.success for metric in metrics)),
            failure_count=int(sum(not metric.success for metric in metrics)),
            success_rate=success_rate,
            success_rate_ci95_low=success_rate_ci95_low,
            success_rate_ci95_high=success_rate_ci95_high,
            score=_summarize_numeric([metric.score for metric in metrics]),
            duration=_summarize_numeric([metric.duration for metric in metrics]),
            num_steps=_summarize_numeric([metric.num_steps for metric in metrics]),
            final_distance_to_target=_summarize_numeric(
                [metric.final_distance_to_target for metric in metrics],
            ),
            max_speed=_summarize_numeric([metric.max_speed for metric in metrics]),
            mean_speed=_summarize_numeric([metric.mean_speed for metric in metrics]),
            active_command_fraction=_summarize_numeric(
                [metric.active_command_fraction for metric in metrics],
            ),
            terminal_state_counts=_sorted_counts(terminal_state_counts),
            failure_terminal_state_counts=_sorted_counts(failure_terminal_state_counts),
        )

    def _persist_json(self, path: Path, payload: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)

    def _persist_csv(
        self,
        path: Path,
        summaries: Sequence[BenchmarkSummaryRow],
    ) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)

        if len(summaries) == 0:
            with path.open("w", encoding="utf-8", newline="") as handle:
                handle.write("")
            return

        terminal_states = sorted(
            {
                terminal_state
                for summary in summaries
                for terminal_state in summary.terminal_state_counts
            },
        )
        rows = [summary.to_csv_dict(terminal_states) for summary in summaries]
        fieldnames = list(rows[0].keys())

        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
