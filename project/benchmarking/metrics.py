from __future__ import annotations

from dataclasses import dataclass
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from project.benchmarking.runner import BenchmarkRunResult, TrialExecutionRecord
from project.benchmarking.spec import JSONScalar


def _load_payload(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in benchmark result payload: {path}")

    return payload


def _extract_duration(time_values: list[Any]) -> float:
    if len(time_values) == 0:
        return 0.0
    return float(time_values[-1])


def _extract_num_steps(time_values: list[Any]) -> int:
    return len(time_values)


def _get_non_empty_series(container: dict[str, Any], key: str) -> list[Any] | None:
    values = container.get(key)
    if not isinstance(values, list) or len(values) == 0:
        return None
    return values


def _coerce_optional_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None

    try:
        numeric_value = float(value)
    except (TypeError, ValueError):
        return None

    if not np.isfinite(numeric_value):
        return None

    return numeric_value


def _extract_final_distance_to_target(log_payload: dict[str, Any]) -> float | None:
    sim_log = log_payload.get("sim_log")
    mission_log = log_payload.get("mission_log")
    if not isinstance(sim_log, dict) or not isinstance(mission_log, dict):
        return None

    sim_x = _get_non_empty_series(sim_log, "p_x")
    sim_y = _get_non_empty_series(sim_log, "p_y")
    sim_z = _get_non_empty_series(sim_log, "p_z")
    mission_x = _get_non_empty_series(mission_log, "p_x")
    mission_y = _get_non_empty_series(mission_log, "p_y")
    mission_z = _get_non_empty_series(mission_log, "p_z")

    if any(values is None for values in (
        sim_x,
        sim_y,
        sim_z,
        mission_x,
        mission_y,
        mission_z,
    )):
        return None

    assert sim_x is not None
    assert sim_y is not None
    assert sim_z is not None
    assert mission_x is not None
    assert mission_y is not None
    assert mission_z is not None

    sim_final = [
        _coerce_optional_float(sim_x[-1]),
        _coerce_optional_float(sim_y[-1]),
        _coerce_optional_float(sim_z[-1]),
    ]
    mission_final = [
        _coerce_optional_float(mission_x[-1]),
        _coerce_optional_float(mission_y[-1]),
        _coerce_optional_float(mission_z[-1]),
    ]

    if any(value is None for value in (*sim_final, *mission_final)):
        return None

    final_error = np.array(
        [
            mission_final[0] - sim_final[0],
            mission_final[1] - sim_final[1],
            mission_final[2] - sim_final[2],
        ],
        dtype=float,
    )
    return float(np.linalg.norm(final_error))


def _extract_speed_stats(log_payload: dict[str, Any]) -> tuple[float | None, float | None]:
    sim_log = log_payload.get("sim_log")
    if not isinstance(sim_log, dict):
        return None, None

    v_x = sim_log.get("v_x")
    v_y = sim_log.get("v_y")
    v_z = sim_log.get("v_z")
    if not all(isinstance(values, list) and len(values) > 0 for values in (v_x, v_y, v_z)):
        return None, None

    speed = np.linalg.norm(
        np.column_stack(
            [
                np.asarray(v_x, dtype=float),
                np.asarray(v_y, dtype=float),
                np.asarray(v_z, dtype=float),
            ]
        ),
        axis=1,
    )
    return float(np.max(speed)), float(np.mean(speed))


def _extract_active_command_fraction(log_payload: dict[str, Any]) -> float | None:
    controller_log = log_payload.get("controller_log")
    if not isinstance(controller_log, dict):
        return None

    f_z_cmd = controller_log.get("f_z_cmd")
    tau_x_cmd = controller_log.get("tau_x_cmd")
    tau_y_cmd = controller_log.get("tau_y_cmd")
    tau_z_cmd = controller_log.get("tau_z_cmd")

    if not all(isinstance(values, list) and len(values) > 0 for values in (
        f_z_cmd,
        tau_x_cmd,
        tau_y_cmd,
        tau_z_cmd,
    )):
        return None

    f_z = np.asarray(f_z_cmd, dtype=float)
    tau_x = np.asarray(tau_x_cmd, dtype=float)
    tau_y = np.asarray(tau_y_cmd, dtype=float)
    tau_z = np.asarray(tau_z_cmd, dtype=float)

    active_tol = 0.01
    active_steps = np.sum(
        (np.abs(f_z) >= active_tol)
        | (np.sqrt(tau_x**2 + tau_y**2 + tau_z**2) >= active_tol)
    )
    return float(active_steps / len(f_z))


@dataclass(frozen=True)
class TrialMetrics:
    trial_id: str
    benchmark_id: str
    benchmark_name: str
    controller_name: str
    condition_id: str
    condition_name: str
    mission_id: str
    mission_name: str
    mission_type: str
    root_seed: int
    simulator_seed: int
    mission_seed: int
    repeat_index: int
    max_time: float
    terminal_state: str
    success: bool
    score: float
    duration: float
    num_steps: int
    final_distance_to_target: float | None
    max_speed: float | None
    mean_speed: float | None
    active_command_fraction: float | None
    system_prompt_hash: str | None
    result_path: str
    controller_model: str | None
    controller_temperature: float | None
    prompt_designer_model: str | None
    prompt_designer_temperature: float | None
    prompt_evolution_enabled: bool
    state_representation: str
    action_representation: str
    temporal_context: str
    failure_awareness: str
    scoring_awareness: str
    cache_size: str
    example_selection: str
    rewrite_aggressiveness: str
    objective_framing: str

    def to_dict(self) -> dict[str, JSONScalar]:
        return {
            "trial_id": self.trial_id,
            "benchmark_id": self.benchmark_id,
            "benchmark_name": self.benchmark_name,
            "controller_name": self.controller_name,
            "condition_id": self.condition_id,
            "condition_name": self.condition_name,
            "mission_id": self.mission_id,
            "mission_name": self.mission_name,
            "mission_type": self.mission_type,
            "root_seed": self.root_seed,
            "simulator_seed": self.simulator_seed,
            "mission_seed": self.mission_seed,
            "repeat_index": self.repeat_index,
            "max_time": self.max_time,
            "terminal_state": self.terminal_state,
            "success": self.success,
            "score": self.score,
            "duration": self.duration,
            "num_steps": self.num_steps,
            "final_distance_to_target": self.final_distance_to_target,
            "max_speed": self.max_speed,
            "mean_speed": self.mean_speed,
            "active_command_fraction": self.active_command_fraction,
            "system_prompt_hash": self.system_prompt_hash,
            "result_path": self.result_path,
            "controller_model": self.controller_model,
            "controller_temperature": self.controller_temperature,
            "prompt_designer_model": self.prompt_designer_model,
            "prompt_designer_temperature": self.prompt_designer_temperature,
            "prompt_evolution_enabled": self.prompt_evolution_enabled,
            "state_representation": self.state_representation,
            "action_representation": self.action_representation,
            "temporal_context": self.temporal_context,
            "failure_awareness": self.failure_awareness,
            "scoring_awareness": self.scoring_awareness,
            "cache_size": self.cache_size,
            "example_selection": self.example_selection,
            "rewrite_aggressiveness": self.rewrite_aggressiveness,
            "objective_framing": self.objective_framing,
        }


@dataclass(frozen=True)
class BenchmarkMetricsResult:
    benchmark_id: str
    output_dir: str
    metrics_json_path: str
    metrics_csv_path: str
    metrics: list[TrialMetrics]


class MetricExtractor:
    def extract_benchmark(self, run_result: BenchmarkRunResult) -> BenchmarkMetricsResult:
        benchmark_dir = Path(run_result.output_dir)
        metrics_json_path = (benchmark_dir / "trial_metrics.json").resolve()
        metrics_csv_path = (benchmark_dir / "trial_metrics.csv").resolve()

        metrics = [
            self.extract_trial_metrics(execution)
            for execution in run_result.executions
        ]

        self._persist_json(metrics_json_path, [metric.to_dict() for metric in metrics])
        self._persist_csv(metrics_csv_path, metrics)

        return BenchmarkMetricsResult(
            benchmark_id=run_result.benchmark_id,
            output_dir=run_result.output_dir,
            metrics_json_path=str(metrics_json_path),
            metrics_csv_path=str(metrics_csv_path),
            metrics=metrics,
        )

    def extract_trial_metrics(self, execution: TrialExecutionRecord) -> TrialMetrics:
        payload = _load_payload(Path(execution.result_path))
        result_payload = payload.get("result")
        if not isinstance(result_payload, dict):
            raise ValueError(
                f'Missing "result" object in benchmark result payload: {execution.result_path}',
            )

        state = result_payload.get("state")
        score = result_payload.get("score")
        log_payload = result_payload.get("log")

        if not isinstance(state, str):
            raise ValueError(
                f'Missing terminal state in benchmark result payload: {execution.result_path}',
            )
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            raise ValueError(
                f'Missing numeric score in benchmark result payload: {execution.result_path}',
            )
        if not isinstance(log_payload, dict):
            raise ValueError(
                f'Missing log payload in benchmark result payload: {execution.result_path}',
            )

        time_values = log_payload.get("time")
        if not isinstance(time_values, list):
            raise ValueError(
                f'Missing time series in benchmark result payload: {execution.result_path}',
            )

        max_speed, mean_speed = _extract_speed_stats(log_payload)

        return TrialMetrics(
            trial_id=execution.trial_id,
            benchmark_id=execution.benchmark_id,
            benchmark_name=execution.benchmark_name,
            controller_name=execution.controller_name,
            condition_id=execution.condition_id,
            condition_name=execution.condition_name,
            mission_id=execution.mission_id,
            mission_name=execution.mission_name,
            mission_type=execution.mission_type,
            root_seed=execution.root_seed,
            simulator_seed=execution.simulator_seed,
            mission_seed=execution.mission_seed,
            repeat_index=execution.repeat_index,
            max_time=execution.max_time,
            terminal_state=state,
            success=state == "SUCCESS",
            score=float(score),
            duration=_extract_duration(time_values),
            num_steps=_extract_num_steps(time_values),
            final_distance_to_target=_extract_final_distance_to_target(log_payload),
            max_speed=max_speed,
            mean_speed=mean_speed,
            active_command_fraction=_extract_active_command_fraction(log_payload),
            system_prompt_hash=execution.system_prompt_hash,
            result_path=execution.result_path,
            controller_model=execution.controller_model,
            controller_temperature=execution.controller_temperature,
            prompt_designer_model=execution.prompt_designer_model,
            prompt_designer_temperature=execution.prompt_designer_temperature,
            prompt_evolution_enabled=execution.prompt_evolution_enabled,
            state_representation=execution.state_representation,
            action_representation=execution.action_representation,
            temporal_context=execution.temporal_context,
            failure_awareness=execution.failure_awareness,
            scoring_awareness=execution.scoring_awareness,
            cache_size=execution.cache_size,
            example_selection=execution.example_selection,
            rewrite_aggressiveness=execution.rewrite_aggressiveness,
            objective_framing=execution.objective_framing,
        )

    def _persist_json(self, path: Path, payload: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)

    def _persist_csv(self, path: Path, metrics: list[TrialMetrics]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)

        rows = [metric.to_dict() for metric in metrics]
        if not rows:
            with path.open("w", encoding="utf-8", newline="") as handle:
                handle.write("")
            return

        fieldnames = list(rows[0].keys())
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
