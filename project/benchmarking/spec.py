from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from enum import StrEnum
import hashlib
import json
from typing import Any, TypeAlias

from project.benchmarking.config import (
    LLMGenerationConfig,
    RuntimeConfig,
    RuntimeSeeds,
    default_controller_llm_config,
    default_prompt_designer_llm_config,
)

JSONScalar: TypeAlias = str | int | float | bool | None
JSONValue: TypeAlias = JSONScalar | list["JSONValue"] | dict[str, "JSONValue"]
JSONObject: TypeAlias = dict[str, JSONValue]


class StateRepresentation(StrEnum):
    RAW = "raw_state_input"
    ERROR_BASED = "error_based_state_input"
    DERIVED = "derived_control_input"


class ActionRepresentation(StrEnum):
    ABSOLUTE = "absolute_output"
    DELTA = "output_delta_added_onto_previous_input"


class TemporalContext(StrEnum):
    HISTORY_ENABLED = "action_and_state_history_enabled"
    NO_HISTORY = "no_history"


class FailureAwareness(StrEnum):
    AWARE = "aware_of_previous_failures"
    UNAWARE = "unaware_of_previous_failures"


class ScoringAwareness(StrEnum):
    AWARE = "aware_of_how_the_model_is_scored"
    UNAWARE = "unaware_of_scoring_details"


class CacheSize(StrEnum):
    SMALL = "small"
    MEDIUM = "medium"
    LARGE = "large"


class ExampleSelectionStrategy(StrEnum):
    TOP = "top"
    TOP_AND_FAILURES = "top_plus_failures"
    DIVERSE = "diverse"


class RewriteAggressiveness(StrEnum):
    CONSERVATIVE = "conservative"
    MODERATE = "moderate"
    FULL = "full"


class ObjectiveFraming(StrEnum):
    STABILITY_FIRST = "stability_first"
    BALANCED = "balanced"
    TARGET_FIRST = "target_first"


def _to_serializable(value: Any) -> JSONValue:
    if is_dataclass(value):
        return {
            field_info.name: _to_serializable(getattr(value, field_info.name))
            for field_info in fields(value)
        }

    if isinstance(value, tuple):
        return [_to_serializable(item) for item in value]

    if isinstance(value, list):
        return [_to_serializable(item) for item in value]

    if isinstance(value, dict):
        return {
            str(key): _to_serializable(item_value)
            for key, item_value in value.items()
        }

    if isinstance(value, StrEnum):
        return str(value)

    if value is None or isinstance(value, (str, int, float, bool)):
        return value

    raise TypeError(f"Unsupported value for benchmark spec serialization: {type(value)!r}")


def _stable_json(value: Any) -> str:
    return json.dumps(
        _to_serializable(value),
        sort_keys=True,
        separators=(",", ":"),
    )


def _to_serializable_object(value: Any) -> JSONObject:
    serialized = _to_serializable(value)
    if not isinstance(serialized, dict):
        raise TypeError("Expected a JSON object during benchmark spec serialization.")
    return serialized


def _stable_id(prefix: str, value: Any) -> str:
    digest = hashlib.sha256(_stable_json(value).encode("utf-8")).hexdigest()[:12]
    return f"{prefix}_{digest}"


@dataclass(frozen=True)
class MissionSpec:
    name: str
    mission_type: str
    params: JSONObject = field(default_factory=dict)

    def __post_init__(self):
        if not self.name:
            raise ValueError("MissionSpec.name must be non-empty.")
        if not self.mission_type:
            raise ValueError("MissionSpec.mission_type must be non-empty.")
        _stable_json(self.params)

    @property
    def mission_id(self) -> str:
        return _stable_id("mission", self.to_dict())

    def to_dict(self) -> JSONObject:
        return _to_serializable_object(self)


@dataclass(frozen=True)
class ControllerKnobs:
    state_representation: StateRepresentation = StateRepresentation.RAW
    action_representation: ActionRepresentation = ActionRepresentation.ABSOLUTE
    temporal_context: TemporalContext = TemporalContext.HISTORY_ENABLED
    failure_awareness: FailureAwareness = FailureAwareness.UNAWARE
    scoring_awareness: ScoringAwareness = ScoringAwareness.UNAWARE
    llm: LLMGenerationConfig = field(default_factory=default_controller_llm_config)

    def to_dict(self) -> JSONObject:
        return _to_serializable_object(self)


@dataclass(frozen=True)
class PromptEvolutionKnobs:
    enabled: bool = False
    cache_size: CacheSize = CacheSize.MEDIUM
    example_selection: ExampleSelectionStrategy = ExampleSelectionStrategy.TOP
    rewrite_aggressiveness: RewriteAggressiveness = RewriteAggressiveness.MODERATE
    objective_framing: ObjectiveFraming = ObjectiveFraming.BALANCED
    llm: LLMGenerationConfig = field(default_factory=default_prompt_designer_llm_config)

    def to_dict(self) -> JSONObject:
        return _to_serializable_object(self)


@dataclass(frozen=True)
class ConditionSpec:
    name: str
    controller_knobs: ControllerKnobs = field(default_factory=ControllerKnobs)
    prompt_evolution_knobs: PromptEvolutionKnobs = field(default_factory=PromptEvolutionKnobs)
    system_prompt: str | None = None
    tags: tuple[str, ...] = ()
    notes: str | None = None

    def __post_init__(self):
        if not self.name:
            raise ValueError("ConditionSpec.name must be non-empty.")
        _stable_json(self.tags)

    @property
    def condition_id(self) -> str:
        return _stable_id("condition", self.to_dict())

    def resolved_system_prompt(self, default_system_prompt: str | None) -> str | None:
        if self.system_prompt is not None:
            return self.system_prompt
        return default_system_prompt

    def to_dict(self) -> JSONObject:
        return _to_serializable_object(self)


@dataclass(frozen=True)
class TrialSpec:
    benchmark_id: str
    benchmark_name: str
    controller_name: str
    condition_id: str
    condition_name: str
    mission: MissionSpec
    root_seed: int
    repeat_index: int
    max_time: float
    system_prompt: str | None
    controller_knobs: ControllerKnobs
    prompt_evolution_knobs: PromptEvolutionKnobs

    def __post_init__(self):
        if self.repeat_index < 0:
            raise ValueError("TrialSpec.repeat_index must be non-negative.")
        if self.max_time <= 0:
            raise ValueError("TrialSpec.max_time must be positive.")

    @property
    def trial_id(self) -> str:
        return _stable_id("trial", self.to_dict())

    def make_runtime_config(self) -> RuntimeConfig:
        return RuntimeConfig(
            seeds=RuntimeSeeds.from_root_seed(self.root_seed),
            controller_llm=self.controller_knobs.llm,
            prompt_designer_llm=self.prompt_evolution_knobs.llm,
        )

    def to_dict(self) -> JSONObject:
        return _to_serializable_object(self)


@dataclass(frozen=True)
class BenchmarkSpec:
    name: str
    controller_name: str
    missions: tuple[MissionSpec, ...]
    conditions: tuple[ConditionSpec, ...]
    root_seeds: tuple[int, ...]
    repeats: int = 1
    max_time: float = 30.0
    default_system_prompt: str | None = None
    notes: str | None = None

    def __post_init__(self):
        if not self.name:
            raise ValueError("BenchmarkSpec.name must be non-empty.")
        if not self.controller_name:
            raise ValueError("BenchmarkSpec.controller_name must be non-empty.")
        if len(self.missions) == 0:
            raise ValueError("BenchmarkSpec.missions must contain at least one mission.")
        if len(self.conditions) == 0:
            raise ValueError("BenchmarkSpec.conditions must contain at least one condition.")
        if len(self.root_seeds) == 0:
            raise ValueError("BenchmarkSpec.root_seeds must contain at least one seed.")
        if self.repeats <= 0:
            raise ValueError("BenchmarkSpec.repeats must be positive.")
        if self.max_time <= 0:
            raise ValueError("BenchmarkSpec.max_time must be positive.")

        condition_names = [condition.name for condition in self.conditions]
        if len(condition_names) != len(set(condition_names)):
            raise ValueError("BenchmarkSpec.conditions must have unique names.")

        mission_names = [mission.name for mission in self.missions]
        if len(mission_names) != len(set(mission_names)):
            raise ValueError("BenchmarkSpec.missions must have unique names.")

    @property
    def benchmark_id(self) -> str:
        return _stable_id("benchmark", self.to_dict())

    def expand_trials(self) -> list[TrialSpec]:
        trials: list[TrialSpec] = []

        for condition in self.conditions:
            for mission in self.missions:
                for root_seed in self.root_seeds:
                    for repeat_index in range(self.repeats):
                        trials.append(
                            TrialSpec(
                                benchmark_id=self.benchmark_id,
                                benchmark_name=self.name,
                                controller_name=self.controller_name,
                                condition_id=condition.condition_id,
                                condition_name=condition.name,
                                mission=mission,
                                root_seed=int(root_seed),
                                repeat_index=repeat_index,
                                max_time=self.max_time,
                                system_prompt=condition.resolved_system_prompt(
                                    self.default_system_prompt,
                                ),
                                controller_knobs=condition.controller_knobs,
                                prompt_evolution_knobs=condition.prompt_evolution_knobs,
                            )
                        )

        return trials

    def to_dict(self) -> JSONObject:
        return _to_serializable_object(self)
