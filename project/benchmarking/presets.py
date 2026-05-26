from __future__ import annotations

from pathlib import Path

from project.benchmarking.spec import (
    BenchmarkSpec,
    ConditionSpec,
    ControllerKnobs,
    MissionSpec,
    StateRepresentation,
    TemporalContext,
)


def _default_llm_system_prompt() -> str:
    prompt_path = (
        Path(__file__).resolve().parents[1]
        / "controller"
        / "LLM"
        / "system_prompt.txt"
    )
    return prompt_path.read_text(encoding="utf-8")


def _make_hover_mission() -> MissionSpec:
    return MissionSpec(
        name="hover",
        mission_type="stability",
        params={
            "hover_point": [0.0, 0.0, 1.0],
            "position_tolerance": 0.5,
        },
    )


def make_lqr_smoke_spec() -> BenchmarkSpec:
    return BenchmarkSpec(
        name="lqr_smoke_benchmark",
        controller_name="lqr",
        missions=(_make_hover_mission(),),
        conditions=(ConditionSpec(name="baseline"),),
        root_seeds=(1234,),
        repeats=1,
        max_time=5.0,
        notes="Deterministic starter benchmark preset for MVP smoke runs.",
    )


def make_llm_smoke_spec() -> BenchmarkSpec:
    return BenchmarkSpec(
        name="llm_smoke_benchmark",
        controller_name="llm",
        missions=(_make_hover_mission(),),
        conditions=(
            ConditionSpec(
                name="raw",
                controller_knobs=ControllerKnobs(
                    state_representation=StateRepresentation.RAW,
                    temporal_context=TemporalContext.HISTORY_ENABLED,
                ),
            ),
            ConditionSpec(
                name="error_based",
                controller_knobs=ControllerKnobs(
                    state_representation=StateRepresentation.ERROR_BASED,
                    temporal_context=TemporalContext.HISTORY_ENABLED,
                ),
            ),
            ConditionSpec(
                name="derived",
                controller_knobs=ControllerKnobs(
                    state_representation=StateRepresentation.DERIVED,
                    temporal_context=TemporalContext.HISTORY_ENABLED,
                ),
            ),
        ),
        root_seeds=(1234,),
        repeats=1,
        max_time=5.0,
        default_system_prompt=_default_llm_system_prompt(),
        notes=(
            "Deterministic starter benchmark preset for comparing raw, "
            "error-based, and derived LLM state inputs with history enabled."
        ),
    )


def make_llm_systematic_specs(
    *,
    root_seeds: tuple[int, ...] = (1234, 2345, 3456),
    repeats: int = 1,
    max_time: float = 5.0,
) -> tuple[BenchmarkSpec, ...]:
    default_system_prompt = _default_llm_system_prompt()
    shared_kwargs = {
        "controller_name": "llm",
        "missions": (_make_hover_mission(),),
        "root_seeds": root_seeds,
        "repeats": repeats,
        "max_time": max_time,
        "default_system_prompt": default_system_prompt,
    }

    return (
        BenchmarkSpec(
            name="llm_raw_history_benchmark",
            conditions=(
                ConditionSpec(
                    name="raw_history",
                    controller_knobs=ControllerKnobs(
                        state_representation=StateRepresentation.RAW,
                        temporal_context=TemporalContext.HISTORY_ENABLED,
                    ),
                ),
            ),
            notes="Systematic benchmark for raw-state LLM control with history enabled.",
            **shared_kwargs,
        ),
        BenchmarkSpec(
            name="llm_raw_no_history_benchmark",
            conditions=(
                ConditionSpec(
                    name="raw_no_history",
                    controller_knobs=ControllerKnobs(
                        state_representation=StateRepresentation.RAW,
                        temporal_context=TemporalContext.NO_HISTORY,
                    ),
                ),
            ),
            notes="Systematic benchmark for raw-state LLM control with no prompt history.",
            **shared_kwargs,
        ),
        BenchmarkSpec(
            name="llm_error_based_history_benchmark",
            conditions=(
                ConditionSpec(
                    name="error_based_history",
                    controller_knobs=ControllerKnobs(
                        state_representation=StateRepresentation.ERROR_BASED,
                        temporal_context=TemporalContext.HISTORY_ENABLED,
                    ),
                ),
            ),
            notes="Systematic benchmark for error-based LLM control with history enabled.",
            **shared_kwargs,
        ),
        BenchmarkSpec(
            name="llm_error_based_no_history_benchmark",
            conditions=(
                ConditionSpec(
                    name="error_based_no_history",
                    controller_knobs=ControllerKnobs(
                        state_representation=StateRepresentation.ERROR_BASED,
                        temporal_context=TemporalContext.NO_HISTORY,
                    ),
                ),
            ),
            notes="Systematic benchmark for error-based LLM control with no prompt history.",
            **shared_kwargs,
        ),
    )
