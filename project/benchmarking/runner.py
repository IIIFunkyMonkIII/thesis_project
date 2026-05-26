from __future__ import annotations

from dataclasses import dataclass
import csv
from datetime import datetime, timezone
from enum import Enum
import hashlib
import json
from pathlib import Path
import re
import time
from typing import Any

import numpy as np

from project.benchmarking.config import (
    LLMGenerationConfig,
    RuntimeConfig,
)
from project.benchmarking.spec import (
    BenchmarkSpec,
    ConditionSpec,
    ControllerKnobs,
    FailureAwareness,
    JSONObject,
    JSONScalar,
    JSONValue,
    MissionSpec,
    PromptEvolutionKnobs,
    ScoringAwareness,
    StateRepresentation,
    TrialSpec,
)
from project.controller.LQR.lqr import Controller as LQRController
from project.controller.base_class import BaseController
from project.coordinator.agent_result import AgentResult
from project.coordinator.coordinator import Coordinator
from project.drone.log import DroneControllerStep, DroneLog
from project.missions.base_class import Mission
from project.missions.stability.stability_mission import StabilityMission
from project.missions.waypoint.missions import (
    translation_mission_random,
    translation_test_mission,
)


_BENCHMARK_NUMBER_PATTERN = re.compile(r"^benchmark_(\d+)(?:_|$)")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _format_duration(seconds: float) -> str:
    seconds = max(0.0, seconds)
    if seconds < 60.0:
        return f"{seconds:.1f}s"

    minutes, remaining_seconds = divmod(seconds, 60.0)
    if minutes < 60.0:
        return f"{int(minutes)}m {remaining_seconds:.0f}s"

    hours, remaining_minutes = divmod(minutes, 60.0)
    return f"{int(hours)}h {int(remaining_minutes)}m"


def _mean_timed_trial_duration(records: list["TrialExecutionRecord"]) -> float | None:
    durations = [
        record.wall_duration_seconds
        for record in records
        if record.wall_duration_seconds is not None
    ]
    if not durations:
        return None
    return sum(durations) / len(durations)


def _llm_model_key(trial: TrialSpec) -> str | None:
    if trial.controller_name != "llm":
        return None
    return trial.controller_knobs.llm.model


def _order_trials_by_llm_model(trials: list[TrialSpec]) -> list[TrialSpec]:
    grouped_trials: dict[str | None, list[TrialSpec]] = {}
    group_order: list[str | None] = []

    for trial in trials:
        group_key = _llm_model_key(trial)
        if group_key not in grouped_trials:
            grouped_trials[group_key] = []
            group_order.append(group_key)
        grouped_trials[group_key].append(trial)

    return [
        trial
        for group_key in group_order
        for trial in grouped_trials[group_key]
    ]


def _warm_up_llm_model(llm_config: LLMGenerationConfig) -> None:
    from project.controller.LLM.controller import warm_up_model

    warm_up_model(llm_config)


def _jsonify(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, Enum):
        return value.name

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, dict):
        return {str(key): _jsonify(item_value) for key, item_value in value.items()}

    if isinstance(value, (list, tuple)):
        return [_jsonify(item) for item in value]

    return value


def _prompt_hash(prompt: str | None) -> str | None:
    if prompt is None:
        return None
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]


def _coerce_float_vector(
    value: JSONValue | None,
    *,
    key: str,
    expected_length: int,
    default: JSONValue | None = None,
) -> np.ndarray:
    if value is None:
        value = default

    if value is None:
        raise ValueError(f'Mission parameter "{key}" is required.')

    if isinstance(value, (str, bool)) or isinstance(value, dict):
        raise ValueError(f'Mission parameter "{key}" must be an array of numbers.')

    arr = np.asarray(value, dtype=float)
    if arr.shape != (expected_length,):
        raise ValueError(f'Mission parameter "{key}" must have shape ({expected_length},).')
    return arr


def _coerce_float_param(
    params: JSONObject,
    key: str,
    *,
    default: float,
) -> float:
    value = params.get(key)
    if value is None:
        return default

    if isinstance(value, bool) or isinstance(value, (list, dict)):
        raise ValueError(f'Mission parameter "{key}" must be numeric.')

    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'Mission parameter "{key}" must be numeric.') from exc


def _coerce_int_param(
    params: JSONObject,
    key: str,
    *,
    default: int,
) -> int:
    value = params.get(key)
    if value is None:
        return default

    if isinstance(value, bool) or isinstance(value, (list, dict)):
        raise ValueError(f'Mission parameter "{key}" must be an integer.')

    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'Mission parameter "{key}" must be an integer.') from exc


def _serialize_log(log: DroneLog) -> dict[str, Any]:
    return {
        "meta_log": _jsonify(log.meta_log.__dict__ if log.meta_log is not None else None),
        "time": _jsonify(log.time),
        "sim_log": _jsonify(log.sim_log.__dict__),
        "controller_log": _jsonify(
            {
                "tau_x_cmd": log.controller_log.tau_x_cmd,
                "tau_y_cmd": log.controller_log.tau_y_cmd,
                "tau_z_cmd": log.controller_log.tau_z_cmd,
                "f_z_cmd": log.controller_log.f_z_cmd,
                "output_valid": log.controller_log.output_valid,
                "output_error": log.controller_log.output_error,
                "raw_response": log.controller_log.raw_response,
                "parse_strategy": log.controller_log.parse_strategy,
                "controller_specific_log": log.controller_log.controller_specific_log,
            }
        ),
        "terminal_controller_data": _serialize_controller_step(
            log.terminal_controller_data,
        ),
        "mission_log": _jsonify(log.mission_log.__dict__),
    }


def _serialize_controller_step(step: DroneControllerStep | None) -> dict[str, Any] | None:
    if step is None:
        return None

    return _jsonify(
        {
            "torque_commands": step.torque_commands,
            "force_command": step.force_command,
            "controller_specific_data": step.controller_specific_data,
            "output_valid": step.output_valid,
            "output_error": step.output_error,
            "raw_response": step.raw_response,
            "parse_strategy": step.parse_strategy,
        }
    )


def _serialize_trial_result(
    trial: TrialSpec,
    result: AgentResult,
    *,
    started_at: str | None = None,
    completed_at: str | None = None,
    wall_duration_seconds: float | None = None,
) -> dict[str, Any]:
    runtime_config = trial.make_runtime_config()
    return {
        "trial": trial.to_dict(),
        "execution": {
            "started_at": started_at,
            "completed_at": completed_at,
            "wall_duration_seconds": wall_duration_seconds,
        },
        "runtime_config": {
            "seeds": _jsonify(runtime_config.seeds.__dict__),
            "controller_llm": _jsonify(runtime_config.controller_llm.__dict__),
            "prompt_designer_llm": _jsonify(runtime_config.prompt_designer_llm.__dict__),
        },
        "result": {
            "score": float(result.score),
            "state": result.state.name,
            "log": _serialize_log(result.log),
        },
    }


def _persist_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(_jsonify(payload), handle, indent=2)


def _resolve_mission(spec: MissionSpec, runtime_config: RuntimeConfig) -> Mission:
    params = spec.params

    if spec.mission_type == "stability":
        return StabilityMission(
            hover_point=_coerce_float_vector(
                params.get("hover_point"),
                key="hover_point",
                expected_length=3,
                default=[0.0, 0.0, _coerce_float_param(params, "target_z", default=1.0)],
            ),
            score=_coerce_float_param(params, "score", default=10.0),
            position_tolerance=_coerce_float_param(
                params,
                "position_tolerance",
                default=0.5,
            ),
            speed_tolerance=_coerce_float_param(
                params,
                "speed_tolerance",
                default=0.15,
            ),
            hold_time=_coerce_float_param(params, "hold_time", default=1.0),
            dt=_coerce_float_param(params, "dt", default=0.04),
        )

    if spec.mission_type == "translation_test":
        origin = _coerce_float_vector(
            params.get("origin"),
            key="origin",
            expected_length=3,
            default=[0.0, 0.0, 1.0],
        )
        return translation_test_mission(
            origin=origin,
            side_length=_coerce_float_param(params, "side_length", default=2.0),
        )

    if spec.mission_type == "translation_random":
        origin = _coerce_float_vector(
            params.get("origin"),
            key="origin",
            expected_length=3,
            default=[0.0, 0.0, 1.0],
        )
        return translation_mission_random(
            origin=origin,
            side_length=_coerce_int_param(params, "side_length", default=4),
            num_waypoints=_coerce_int_param(params, "num_waypoints", default=2),
            rng=runtime_config.make_mission_rng(),
        )

    raise ValueError(f'Unsupported mission type "{spec.mission_type}".')


def _validate_prompt_evolution_support(knobs: PromptEvolutionKnobs) -> None:
    if knobs.enabled:
        raise NotImplementedError(
            "Prompt evolution execution is not implemented in BenchmarkRunner yet.",
        )


def _validate_llm_controller_support(condition: ConditionSpec) -> None:
    supported_state_representations = {
        StateRepresentation.RAW,
        StateRepresentation.ERROR_BASED,
        StateRepresentation.DERIVED,
    }
    if condition.controller_knobs.state_representation not in supported_state_representations:
        raise NotImplementedError(
            "The current LLM benchmark runner only supports raw, error_based, "
            "and derived state representations.",
        )

    default_knobs = ControllerKnobs(
        state_representation=condition.controller_knobs.state_representation,
        action_representation=condition.controller_knobs.action_representation,
        temporal_context=condition.controller_knobs.temporal_context,
        failure_awareness=condition.controller_knobs.failure_awareness,
        scoring_awareness=condition.controller_knobs.scoring_awareness,
        llm=condition.controller_knobs.llm,
    )
    if condition.controller_knobs != default_knobs:
        raise NotImplementedError(
            "The current LLM benchmark runner only supports the implemented runtime "
            "controller settings: raw, error-based, or derived state; absolute "
            "or delta actions; history toggled on or off; failure-aware or "
            "failure-unaware; and scoring-aware or scoring-unaware.",
        )


def _validate_lqr_controller_support(condition: ConditionSpec) -> None:
    if condition.controller_knobs != ControllerKnobs():
        raise NotImplementedError(
            "The current LQR benchmark runner only supports the default controller knobs.",
        )


def _validate_constant_thrust_controller_support(condition: ConditionSpec) -> None:
    if condition.controller_knobs != ControllerKnobs():
        raise NotImplementedError(
            "The constant-thrust benchmark runner only supports the default controller knobs.",
        )


def _constant_thrust_f_z_from_condition_name(condition_name: str) -> float:
    match = re.fullmatch(r"constant_fz_(\d+(?:p\d+)?)", condition_name)
    if match is None:
        raise ValueError(
            'Constant-thrust condition names must look like "constant_fz_5" '
            'or "constant_fz_4p75".',
        )
    return float(match.group(1).replace("p", "."))


def _resolve_controller(trial: TrialSpec) -> BaseController:
    runtime_config = trial.make_runtime_config()
    condition = ConditionSpec(
        name=trial.condition_name,
        controller_knobs=trial.controller_knobs,
        prompt_evolution_knobs=trial.prompt_evolution_knobs,
        system_prompt=trial.system_prompt,
    )

    _validate_prompt_evolution_support(condition.prompt_evolution_knobs)

    if trial.controller_name == "llm":
        from project.controller.LLM.controller import Controller as LLMController

        _validate_llm_controller_support(condition)
        if trial.system_prompt is None:
            raise ValueError("LLM trials require a resolved system prompt.")
        return LLMController(
            system_prompt=trial.system_prompt,
            llm_config=runtime_config.controller_llm,
            temporal_context=trial.controller_knobs.temporal_context,
            state_representation=trial.controller_knobs.state_representation,
            action_representation=trial.controller_knobs.action_representation,
            failure_awareness=trial.controller_knobs.failure_awareness,
            scoring_awareness=trial.controller_knobs.scoring_awareness,
        )

    if trial.controller_name == "lqr":
        _validate_lqr_controller_support(condition)
        return LQRController()

    if trial.controller_name == "constant_thrust":
        from project.controller.constant_thrust import Controller as ConstantThrustController

        _validate_constant_thrust_controller_support(condition)
        return ConstantThrustController(
            f_z=_constant_thrust_f_z_from_condition_name(trial.condition_name),
        )

    raise ValueError(f'Unsupported controller "{trial.controller_name}".')


@dataclass(frozen=True)
class TrialExecutionRecord:
    trial_id: str
    benchmark_id: str
    benchmark_number: int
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
    system_prompt_hash: str | None
    result_path: str
    video_path: str | None
    started_at: str | None
    completed_at: str | None
    wall_duration_seconds: float | None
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

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "TrialExecutionRecord":
        return cls(
            trial_id=str(payload["trial_id"]),
            benchmark_id=str(payload["benchmark_id"]),
            benchmark_number=int(payload["benchmark_number"]),
            benchmark_name=str(payload["benchmark_name"]),
            controller_name=str(payload["controller_name"]),
            condition_id=str(payload["condition_id"]),
            condition_name=str(payload["condition_name"]),
            mission_id=str(payload["mission_id"]),
            mission_name=str(payload["mission_name"]),
            mission_type=str(payload["mission_type"]),
            root_seed=int(payload["root_seed"]),
            simulator_seed=int(payload["simulator_seed"]),
            mission_seed=int(payload["mission_seed"]),
            repeat_index=int(payload["repeat_index"]),
            max_time=float(payload["max_time"]),
            system_prompt_hash=(
                None
                if payload.get("system_prompt_hash") is None
                else str(payload["system_prompt_hash"])
            ),
            result_path=str(payload["result_path"]),
            video_path=(
                None
                if payload.get("video_path") is None
                else str(payload["video_path"])
            ),
            started_at=None if payload.get("started_at") is None else str(payload["started_at"]),
            completed_at=(
                None if payload.get("completed_at") is None else str(payload["completed_at"])
            ),
            wall_duration_seconds=(
                None
                if payload.get("wall_duration_seconds") is None
                else float(payload["wall_duration_seconds"])
            ),
            controller_model=(
                None
                if payload.get("controller_model") is None
                else str(payload["controller_model"])
            ),
            controller_temperature=(
                None
                if payload.get("controller_temperature") is None
                else float(payload["controller_temperature"])
            ),
            prompt_designer_model=(
                None
                if payload.get("prompt_designer_model") is None
                else str(payload["prompt_designer_model"])
            ),
            prompt_designer_temperature=(
                None
                if payload.get("prompt_designer_temperature") is None
                else float(payload["prompt_designer_temperature"])
            ),
            prompt_evolution_enabled=bool(payload["prompt_evolution_enabled"]),
            state_representation=str(payload["state_representation"]),
            action_representation=str(payload["action_representation"]),
            temporal_context=str(payload["temporal_context"]),
            failure_awareness=str(payload["failure_awareness"]),
            scoring_awareness=str(payload["scoring_awareness"]),
            cache_size=str(payload["cache_size"]),
            example_selection=str(payload["example_selection"]),
            rewrite_aggressiveness=str(payload["rewrite_aggressiveness"]),
            objective_framing=str(payload["objective_framing"]),
        )

    def to_dict(self) -> dict[str, JSONScalar]:
        return {
            "trial_id": self.trial_id,
            "benchmark_id": self.benchmark_id,
            "benchmark_number": self.benchmark_number,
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
            "system_prompt_hash": self.system_prompt_hash,
            "result_path": self.result_path,
            "video_path": self.video_path,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "wall_duration_seconds": self.wall_duration_seconds,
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

    @property
    def log_path(self) -> str:
        return self.result_path


@dataclass(frozen=True)
class BenchmarkRunResult:
    benchmark_id: str
    benchmark_number: int
    output_dir: str
    videos_dir: str | None
    spec_path: str
    executions_json_path: str
    executions_csv_path: str
    executions: list[TrialExecutionRecord]

    @property
    def trials_json_path(self) -> str:
        return self.executions_json_path

    @property
    def trials_csv_path(self) -> str:
        return self.executions_csv_path

    @property
    def trials(self) -> list[TrialExecutionRecord]:
        return self.executions


@dataclass(frozen=True)
class BenchmarkRunManifest:
    benchmark_id: str
    benchmark_number: int
    benchmark_name: str
    controller_name: str
    status: str
    total_trials: int
    completed_trials: int
    record_videos: bool
    output_dir: str
    spec_path: str
    executions_json_path: str
    executions_csv_path: str
    started_at: str
    updated_at: str
    completed_at: str | None = None
    failed_at: str | None = None
    failure_message: str | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "BenchmarkRunManifest":
        return cls(
            benchmark_id=str(payload["benchmark_id"]),
            benchmark_number=int(payload["benchmark_number"]),
            benchmark_name=str(payload["benchmark_name"]),
            controller_name=str(payload["controller_name"]),
            status=str(payload["status"]),
            total_trials=int(payload["total_trials"]),
            completed_trials=int(payload["completed_trials"]),
            record_videos=bool(payload["record_videos"]),
            output_dir=str(payload["output_dir"]),
            spec_path=str(payload["spec_path"]),
            executions_json_path=str(payload["executions_json_path"]),
            executions_csv_path=str(payload["executions_csv_path"]),
            started_at=str(payload["started_at"]),
            updated_at=str(payload["updated_at"]),
            completed_at=(
                None if payload.get("completed_at") is None else str(payload["completed_at"])
            ),
            failed_at=None if payload.get("failed_at") is None else str(payload["failed_at"]),
            failure_message=(
                None
                if payload.get("failure_message") is None
                else str(payload["failure_message"])
            ),
        )

    def to_dict(self) -> dict[str, JSONScalar]:
        return {
            "benchmark_id": self.benchmark_id,
            "benchmark_number": self.benchmark_number,
            "benchmark_name": self.benchmark_name,
            "controller_name": self.controller_name,
            "status": self.status,
            "total_trials": self.total_trials,
            "completed_trials": self.completed_trials,
            "record_videos": self.record_videos,
            "output_dir": self.output_dir,
            "spec_path": self.spec_path,
            "executions_json_path": self.executions_json_path,
            "executions_csv_path": self.executions_csv_path,
            "started_at": self.started_at,
            "updated_at": self.updated_at,
            "completed_at": self.completed_at,
            "failed_at": self.failed_at,
            "failure_message": self.failure_message,
        }


class BenchmarkRunner:
    def __init__(
        self,
        output_root: str | Path = "benchmark_runs",
        *,
        record_videos: bool = False,
    ):
        self.output_root = Path(output_root)
        self.record_videos = record_videos

    def _next_benchmark_number(self) -> int:
        self.output_root.mkdir(parents=True, exist_ok=True)

        benchmark_dirs = [
            path
            for path in self.output_root.iterdir()
            if path.is_dir() and path.name.startswith("benchmark_")
        ]

        max_parsed_number = 0
        for path in benchmark_dirs:
            match = _BENCHMARK_NUMBER_PATTERN.match(path.name)
            if match is None:
                continue
            max_parsed_number = max(max_parsed_number, int(match.group(1)))

        return max(len(benchmark_dirs), max_parsed_number) + 1

    @staticmethod
    def _benchmark_dir_name(benchmark_id: str, benchmark_number: int) -> str:
        benchmark_suffix = benchmark_id.removeprefix("benchmark_")
        return f"benchmark_{benchmark_number:04d}_{benchmark_suffix}"

    @staticmethod
    def _manifest_path(benchmark_dir: Path) -> Path:
        return benchmark_dir / "manifest.json"

    @staticmethod
    def _load_json(path: Path) -> Any:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)

    def _load_manifest(self, benchmark_dir: Path) -> BenchmarkRunManifest:
        payload = self._load_json(self._manifest_path(benchmark_dir))
        if not isinstance(payload, dict):
            raise ValueError(f"Expected JSON object manifest in {benchmark_dir}.")
        return BenchmarkRunManifest.from_dict(payload)

    def _persist_manifest(self, manifest: BenchmarkRunManifest) -> None:
        _persist_json(Path(manifest.output_dir) / "manifest.json", manifest.to_dict())

    def _load_execution_records(self, path: Path) -> list[TrialExecutionRecord]:
        if not path.exists():
            return []

        payload = self._load_json(path)
        if not isinstance(payload, list):
            raise ValueError(f"Expected JSON list of executions in {path}.")
        return [TrialExecutionRecord.from_dict(item) for item in payload if isinstance(item, dict)]

    def _persist_execution_records(
        self,
        json_path: Path,
        csv_path: Path,
        execution_records: list[TrialExecutionRecord],
    ) -> None:
        _persist_json(json_path, [record.to_dict() for record in execution_records])
        self._persist_csv(csv_path, execution_records)

    def _persist_index(self) -> None:
        self.output_root.mkdir(parents=True, exist_ok=True)
        manifests: list[BenchmarkRunManifest] = []

        for path in sorted(self.output_root.iterdir()):
            if not path.is_dir() or not path.name.startswith("benchmark_"):
                continue
            manifest_path = self._manifest_path(path)
            if not manifest_path.exists():
                continue
            manifests.append(self._load_manifest(path))

        index_path = self.output_root / "index.csv"
        rows = [manifest.to_dict() for manifest in manifests]
        if not rows:
            with index_path.open("w", encoding="utf-8", newline="") as handle:
                handle.write("")
            return

        fieldnames = list(rows[0].keys())
        with index_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    def _find_resumable_benchmark_dir(self, spec: BenchmarkSpec) -> Path | None:
        self.output_root.mkdir(parents=True, exist_ok=True)

        candidates: list[tuple[int, Path]] = []
        for path in self.output_root.iterdir():
            if not path.is_dir() or not path.name.startswith("benchmark_"):
                continue
            match = _BENCHMARK_NUMBER_PATTERN.match(path.name)
            if match is None:
                continue
            manifest_path = self._manifest_path(path)
            spec_path = path / "spec.json"
            if not manifest_path.exists() or not spec_path.exists():
                continue
            candidates.append((int(match.group(1)), path))

        for _, path in sorted(candidates, key=lambda item: item[0], reverse=True):
            manifest = self._load_manifest(path)
            if manifest.benchmark_id != spec.benchmark_id:
                continue
            if manifest.completed_trials >= manifest.total_trials:
                continue
            if manifest.status not in {"running", "failed"}:
                continue
            persisted_spec = self._load_json(path / "spec.json")
            if persisted_spec != spec.to_dict():
                continue
            return path

        return None

    @staticmethod
    def _describe_trial(trial: TrialSpec) -> str:
        return (
            f"{trial.condition_name} / {trial.mission.name} "
            f"(seed={trial.root_seed}, repeat={trial.repeat_index})"
        )

    def run_benchmark(self, spec: BenchmarkSpec) -> BenchmarkRunResult:
        benchmark_dir = self._find_resumable_benchmark_dir(spec)
        is_resumed = benchmark_dir is not None
        if benchmark_dir is None:
            benchmark_number = self._next_benchmark_number()
            benchmark_dir = (
                self.output_root
                / self._benchmark_dir_name(spec.benchmark_id, benchmark_number)
            ).resolve()
        else:
            benchmark_number = self._load_manifest(benchmark_dir).benchmark_number
        results_dir = benchmark_dir / "results"
        videos_dir = benchmark_dir / "videos" if self.record_videos else None
        benchmark_dir.mkdir(parents=True, exist_ok=True)
        results_dir.mkdir(parents=True, exist_ok=True)
        if videos_dir is not None:
            videos_dir.mkdir(parents=True, exist_ok=True)

        spec_path = benchmark_dir / "spec.json"
        executions_json_path = benchmark_dir / "executions.json"
        executions_csv_path = benchmark_dir / "executions.csv"

        _persist_json(spec_path, spec.to_dict())

        manifest_path = self._manifest_path(benchmark_dir)
        execution_records = self._load_execution_records(executions_json_path)
        if manifest_path.exists():
            existing_manifest = self._load_manifest(benchmark_dir)
            manifest = BenchmarkRunManifest(
                benchmark_id=existing_manifest.benchmark_id,
                benchmark_number=existing_manifest.benchmark_number,
                benchmark_name=existing_manifest.benchmark_name,
                controller_name=existing_manifest.controller_name,
                status="running",
                total_trials=len(spec.expand_trials()),
                completed_trials=len(execution_records),
                record_videos=self.record_videos,
                output_dir=str(benchmark_dir),
                spec_path=str(spec_path),
                executions_json_path=str(executions_json_path),
                executions_csv_path=str(executions_csv_path),
                started_at=existing_manifest.started_at,
                updated_at=_utc_now_iso(),
                completed_at=None,
                failed_at=None,
                failure_message=None,
            )
        else:
            manifest = BenchmarkRunManifest(
                benchmark_id=spec.benchmark_id,
                benchmark_number=benchmark_number,
                benchmark_name=spec.name,
                controller_name=spec.controller_name,
                status="running",
                total_trials=len(spec.expand_trials()),
                completed_trials=len(execution_records),
                record_videos=self.record_videos,
                output_dir=str(benchmark_dir),
                spec_path=str(spec_path),
                executions_json_path=str(executions_json_path),
                executions_csv_path=str(executions_csv_path),
                started_at=_utc_now_iso(),
                updated_at=_utc_now_iso(),
            )
        self._persist_manifest(manifest)
        self._persist_execution_records(executions_json_path, executions_csv_path, execution_records)
        self._persist_index()

        trials = _order_trials_by_llm_model(spec.expand_trials())
        completed_trial_ids = {record.trial_id for record in execution_records}
        warmed_llm_models: set[str] = set()
        resume_prefix = "Resuming" if is_resumed else "Starting"
        print(
            f"{resume_prefix} benchmark {benchmark_number}: {spec.name} "
            f"({len(execution_records)}/{len(trials)} completed)",
        )

        try:
            for trial_index, trial in enumerate(trials, start=1):
                if trial.trial_id in completed_trial_ids:
                    print(
                        f"[benchmark {benchmark_number} | {trial_index}/{len(trials)}] "
                        f"Skipping completed trial: {self._describe_trial(trial)}",
                    )
                    continue
                llm_model = _llm_model_key(trial)
                if llm_model is not None and llm_model not in warmed_llm_models:
                    print(
                        f"[benchmark {benchmark_number}] Warming LLM model: {llm_model}",
                    )
                    _warm_up_llm_model(trial.controller_knobs.llm)
                    warmed_llm_models.add(llm_model)
                print(
                    f"[benchmark {benchmark_number} | {trial_index}/{len(trials)}] "
                    f"Running trial: {self._describe_trial(trial)}",
                )
                record = self.run_trial(
                    trial,
                    benchmark_number=benchmark_number,
                    output_dir=results_dir,
                    video_output_dir=videos_dir,
                )
                execution_records.append(record)
                completed_trial_ids.add(record.trial_id)
                self._persist_execution_records(
                    executions_json_path,
                    executions_csv_path,
                    execution_records,
                )
                manifest = BenchmarkRunManifest(
                    benchmark_id=manifest.benchmark_id,
                    benchmark_number=manifest.benchmark_number,
                    benchmark_name=manifest.benchmark_name,
                    controller_name=manifest.controller_name,
                    status="running",
                    total_trials=manifest.total_trials,
                    completed_trials=len(execution_records),
                    record_videos=manifest.record_videos,
                    output_dir=manifest.output_dir,
                    spec_path=manifest.spec_path,
                    executions_json_path=manifest.executions_json_path,
                    executions_csv_path=manifest.executions_csv_path,
                    started_at=manifest.started_at,
                    updated_at=_utc_now_iso(),
                    completed_at=None,
                    failed_at=None,
                    failure_message=None,
                )
                self._persist_manifest(manifest)
                self._persist_index()
                mean_duration = _mean_timed_trial_duration(execution_records)
                timing_summary = ""
                if mean_duration is not None:
                    remaining_trials = len(trials) - len(execution_records)
                    estimated_remaining = remaining_trials * mean_duration
                    trials_per_hour = 3600.0 / mean_duration if mean_duration > 0.0 else 0.0
                    timing_summary = (
                        f" | avg {_format_duration(mean_duration)}/trial, "
                        f"{trials_per_hour:.1f} trials/hour, "
                        f"ETA {_format_duration(estimated_remaining)}"
                    )
                print(
                    f"[benchmark {benchmark_number} | {trial_index}/{len(trials)}] "
                    f"Finished trial in {_format_duration(record.wall_duration_seconds or 0.0)}: "
                    f"{self._describe_trial(trial)}{timing_summary}",
                )
        except Exception as exc:
            manifest = BenchmarkRunManifest(
                benchmark_id=manifest.benchmark_id,
                benchmark_number=manifest.benchmark_number,
                benchmark_name=manifest.benchmark_name,
                controller_name=manifest.controller_name,
                status="failed",
                total_trials=manifest.total_trials,
                completed_trials=len(execution_records),
                record_videos=manifest.record_videos,
                output_dir=manifest.output_dir,
                spec_path=manifest.spec_path,
                executions_json_path=manifest.executions_json_path,
                executions_csv_path=manifest.executions_csv_path,
                started_at=manifest.started_at,
                updated_at=_utc_now_iso(),
                completed_at=None,
                failed_at=_utc_now_iso(),
                failure_message=str(exc),
            )
            self._persist_manifest(manifest)
            self._persist_execution_records(executions_json_path, executions_csv_path, execution_records)
            self._persist_index()
            print(
                f"Benchmark {benchmark_number} failed after {len(execution_records)}/{len(trials)} "
                f"completed trials: {exc}",
            )
            raise

        manifest = BenchmarkRunManifest(
            benchmark_id=manifest.benchmark_id,
            benchmark_number=manifest.benchmark_number,
            benchmark_name=manifest.benchmark_name,
            controller_name=manifest.controller_name,
            status="completed",
            total_trials=manifest.total_trials,
            completed_trials=len(execution_records),
            record_videos=manifest.record_videos,
            output_dir=manifest.output_dir,
            spec_path=manifest.spec_path,
            executions_json_path=manifest.executions_json_path,
            executions_csv_path=manifest.executions_csv_path,
            started_at=manifest.started_at,
            updated_at=_utc_now_iso(),
            completed_at=_utc_now_iso(),
            failed_at=None,
            failure_message=None,
        )
        self._persist_manifest(manifest)
        self._persist_execution_records(executions_json_path, executions_csv_path, execution_records)
        self._persist_index()
        print(
            f"Completed benchmark {benchmark_number}: {spec.name} "
            f"({len(execution_records)}/{len(trials)} trials)",
        )
        mean_duration = _mean_timed_trial_duration(execution_records)
        if mean_duration is not None:
            trials_per_hour = 3600.0 / mean_duration if mean_duration > 0.0 else 0.0
            print(
                f"Timing summary: avg {_format_duration(mean_duration)}/trial, "
                f"{trials_per_hour:.1f} trials/hour",
            )

        return BenchmarkRunResult(
            benchmark_id=spec.benchmark_id,
            benchmark_number=benchmark_number,
            output_dir=str(benchmark_dir),
            videos_dir=str(videos_dir) if videos_dir is not None else None,
            spec_path=str(spec_path),
            executions_json_path=str(executions_json_path),
            executions_csv_path=str(executions_csv_path),
            executions=execution_records,
        )

    def run_trial(
        self,
        trial: TrialSpec,
        *,
        benchmark_number: int,
        output_dir: str | Path,
        video_output_dir: str | Path | None = None,
    ) -> TrialExecutionRecord:
        started_at = _utc_now_iso()
        started_monotonic = time.monotonic()
        runtime_config = trial.make_runtime_config()
        mission = _resolve_mission(trial.mission, runtime_config)
        controller = _resolve_controller(trial)

        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        result_path = (output_path / f"{trial.trial_id}.json").resolve()
        video_path: Path | None = None
        videos: list[dict[str, str]] | None = None
        if video_output_dir is not None:
            video_output_path = Path(video_output_dir)
            video_output_path.mkdir(parents=True, exist_ok=True)
            video_path = (video_output_path / f"{trial.trial_id}.mp4").resolve()
            videos = [
                {
                    "view_name": "back",
                    "file_name": str(video_path),
                },
            ]

        agent_name = "benchmark_agent"
        coordinator = Coordinator(simulator_seed=runtime_config.seeds.simulator_seed)

        try:
            coordinator.add_agent(
                name=agent_name,
                controller=controller,
                mission=mission,
            )
            results = coordinator.run(max_time=trial.max_time, videos=videos)
            result = results[agent_name]
        finally:
            coordinator.simulator.disconnect()

        completed_at = _utc_now_iso()
        wall_duration_seconds = time.monotonic() - started_monotonic

        _persist_json(
            result_path,
            _serialize_trial_result(
                trial,
                result,
                started_at=started_at,
                completed_at=completed_at,
                wall_duration_seconds=wall_duration_seconds,
            ),
        )
        return self._build_execution_record(
            trial,
            benchmark_number,
            runtime_config,
            result_path,
            video_path=video_path,
            started_at=started_at,
            completed_at=completed_at,
            wall_duration_seconds=wall_duration_seconds,
        )

    def _build_execution_record(
        self,
        trial: TrialSpec,
        benchmark_number: int,
        runtime_config: RuntimeConfig,
        result_path: Path,
        *,
        video_path: Path | None,
        started_at: str | None,
        completed_at: str | None,
        wall_duration_seconds: float | None,
    ) -> TrialExecutionRecord:
        controller_model: str | None = None
        controller_temperature: float | None = None
        if trial.controller_name == "llm":
            controller_model = runtime_config.controller_llm.model
            controller_temperature = runtime_config.controller_llm.temperature

        prompt_designer_model: str | None = None
        prompt_designer_temperature: float | None = None
        if trial.prompt_evolution_knobs.enabled:
            prompt_designer_model = runtime_config.prompt_designer_llm.model
            prompt_designer_temperature = runtime_config.prompt_designer_llm.temperature

        return TrialExecutionRecord(
            trial_id=trial.trial_id,
            benchmark_id=trial.benchmark_id,
            benchmark_number=benchmark_number,
            benchmark_name=trial.benchmark_name,
            controller_name=trial.controller_name,
            condition_id=trial.condition_id,
            condition_name=trial.condition_name,
            mission_id=trial.mission.mission_id,
            mission_name=trial.mission.name,
            mission_type=trial.mission.mission_type,
            root_seed=trial.root_seed,
            simulator_seed=runtime_config.seeds.simulator_seed,
            mission_seed=runtime_config.seeds.mission_seed,
            repeat_index=trial.repeat_index,
            max_time=trial.max_time,
            system_prompt_hash=_prompt_hash(trial.system_prompt),
            result_path=str(result_path),
            video_path=str(video_path) if video_path is not None else None,
            started_at=started_at,
            completed_at=completed_at,
            wall_duration_seconds=wall_duration_seconds,
            controller_model=controller_model,
            controller_temperature=controller_temperature,
            prompt_designer_model=prompt_designer_model,
            prompt_designer_temperature=prompt_designer_temperature,
            prompt_evolution_enabled=trial.prompt_evolution_knobs.enabled,
            state_representation=str(trial.controller_knobs.state_representation),
            action_representation=str(trial.controller_knobs.action_representation),
            temporal_context=str(trial.controller_knobs.temporal_context),
            failure_awareness=str(trial.controller_knobs.failure_awareness),
            scoring_awareness=str(trial.controller_knobs.scoring_awareness),
            cache_size=str(trial.prompt_evolution_knobs.cache_size),
            example_selection=str(trial.prompt_evolution_knobs.example_selection),
            rewrite_aggressiveness=str(trial.prompt_evolution_knobs.rewrite_aggressiveness),
            objective_framing=str(trial.prompt_evolution_knobs.objective_framing),
        )

    def _persist_csv(
        self,
        path: Path,
        execution_records: list[TrialExecutionRecord],
    ) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)

        rows = [record.to_dict() for record in execution_records]
        if not rows:
            with path.open("w", encoding="utf-8", newline="") as handle:
                handle.write("")
            return

        fieldnames = list(rows[0].keys())
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
