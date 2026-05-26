from __future__ import annotations

import re
from pathlib import Path

from project.benchmarking import (
    ActionRepresentation,
    BenchmarkSpec,
    ConditionSpec,
    ControllerKnobs,
    FailureAwareness,
    LLMGenerationConfig,
    MissionSpec,
    ScoringAwareness,
    StateRepresentation,
    TemporalContext,
    run_and_summarize_benchmark,
)


# Edit these values directly when you want to change the benchmark.
OUTPUT_ROOT = Path("benchmark_runs/focused_7b_model_sweep_expanded")
MODEL_LIST_PATH = Path("project/benchmarking/models.txt")
BASE_PROMPT_LIST_PATH = Path("project/benchmarking/base_prompts.txt")
SELECTED_BASE_PROMPT_LABELS = ("lean_nudge",)
RECORD_VIDEOS = False
MODEL_TEMPERATURES = (0.0,)
MODEL_TIMEOUT_SECONDS = 60.0
MODEL_FIRST_CALL_TIMEOUT_SECONDS = 240.0
MODEL_KEEP_ALIVE = "2m"

ROOT_SEEDS = (1234, 5678)
REPEATS = 1
MAX_TIME = 5.0

STATE_REPRESENTATION = StateRepresentation.DERIVED
TEMPORAL_CONTEXTS = (
    TemporalContext.HISTORY_ENABLED,
    TemporalContext.NO_HISTORY,
)
ACTION_REPRESENTATIONS = (
    ActionRepresentation.ABSOLUTE,
    ActionRepresentation.DELTA,
)
FAILURE_AWARENESSES = (
    FailureAwareness.UNAWARE,
)
SCORING_AWARENESSES = (
    ScoringAwareness.UNAWARE,
)


def _slug_label(label: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", label.strip().lower()).strip("_")
    if not slug:
        raise ValueError(f'Could not create a safe label from "{label}".')
    return slug


def _label_from_path(path: Path) -> str:
    return _slug_label(path.stem)


def _resolve_prompt_path(raw_path: str, list_path: Path) -> Path:
    prompt_path = Path(raw_path).expanduser()
    if prompt_path.is_absolute():
        return prompt_path

    relative_to_list = list_path.parent / prompt_path
    if relative_to_list.exists():
        return relative_to_list

    return prompt_path


def _default_llm_system_prompt() -> str:
    prompt_path = (
        Path(__file__).resolve().parents[1]
        / "controller"
        / "LLM"
        / "system_prompt.txt"
    )
    return prompt_path.read_text(encoding="utf-8")


def _load_model_names(path: Path) -> tuple[str, ...]:
    model_names = tuple(
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    )
    if not model_names:
        raise ValueError(f"No model names configured in {path}.")
    return model_names


def _load_base_prompts(path: Path) -> tuple[tuple[str, str], ...]:
    """Load prompt variants from a text file.

    Each non-comment line can be either:
    - path/to/prompt.txt
    - label = path/to/prompt.txt
    """
    prompt_variants: list[tuple[str, str]] = []
    seen_labels: set[str] = set()

    for line_number, raw_line in enumerate(
        path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        line = raw_line.strip()
        if not line or line.lstrip().startswith("#"):
            continue

        if "=" in line:
            raw_label, raw_prompt_path = line.split("=", maxsplit=1)
            label = _slug_label(raw_label)
            prompt_path_text = raw_prompt_path.strip()
        else:
            prompt_path_text = line
            label = _label_from_path(Path(prompt_path_text))

        if not label:
            raise ValueError(
                f"Missing base prompt label in {path} on line {line_number}.",
            )
        if not prompt_path_text:
            raise ValueError(
                f"Missing base prompt path in {path} on line {line_number}.",
            )
        if label in seen_labels:
            raise ValueError(f'Duplicate base prompt label "{label}" in {path}.')

        prompt_path = _resolve_prompt_path(prompt_path_text, path)
        prompt_variants.append(
            (
                label,
                prompt_path.read_text(encoding="utf-8"),
            )
        )
        seen_labels.add(label)

    if not prompt_variants:
        raise ValueError(f"No base prompts configured in {path}.")

    return tuple(prompt_variants)


def _select_base_prompts(
    base_prompts: tuple[tuple[str, str], ...],
) -> tuple[tuple[str, str], ...]:
    if SELECTED_BASE_PROMPT_LABELS is None:
        return base_prompts

    selected_labels = {_slug_label(label) for label in SELECTED_BASE_PROMPT_LABELS}
    selected_prompts = tuple(
        (label, prompt)
        for label, prompt in base_prompts
        if label in selected_labels
    )
    found_labels = {label for label, _ in selected_prompts}
    missing_labels = sorted(selected_labels - found_labels)
    if missing_labels:
        raise ValueError(
            "Selected base prompt label(s) not found in "
            f"{BASE_PROMPT_LIST_PATH}: {', '.join(missing_labels)}",
        )
    return selected_prompts


def _hover_mission() -> MissionSpec:
    return MissionSpec(
        name="hover",
        mission_type="stability",
        params={
            "hover_point": [0.0, 0.0, 1.0],
            "position_tolerance": 0.5,
        },
    )


def _condition_name(
    base_prompt_label: str,
    model_name: str,
    model_temperature: float,
    temporal_context: TemporalContext,
    action_representation: ActionRepresentation,
    failure_awareness: FailureAwareness,
    scoring_awareness: ScoringAwareness,
) -> str:
    prompt_label = _slug_label(base_prompt_label)
    model_label = _slug_label(model_name)
    temperature_label = f"temp_{model_temperature:g}".replace("-", "m").replace(".", "p")

    action_label = {
        ActionRepresentation.ABSOLUTE: "absolute",
        ActionRepresentation.DELTA: "delta",
    }[action_representation]

    state_label = {
        StateRepresentation.RAW: "raw",
        StateRepresentation.ERROR_BASED: "error_based",
        StateRepresentation.DERIVED: "derived",
    }[STATE_REPRESENTATION]

    temporal_label = {
        TemporalContext.HISTORY_ENABLED: "history",
        TemporalContext.NO_HISTORY: "no_history",
    }[temporal_context]

    failure_label = {
        FailureAwareness.UNAWARE: "failure_ignorant",
        FailureAwareness.AWARE: "failure_aware",
    }[failure_awareness]

    scoring_label = {
        ScoringAwareness.UNAWARE: "scoring_ignorant",
        ScoringAwareness.AWARE: "scoring_aware",
    }[scoring_awareness]

    return (
        f"{prompt_label}_{model_label}_{temperature_label}_{action_label}_"
        f"{state_label}_{temporal_label}_{failure_label}_{scoring_label}"
    )


def make_benchmark_spec() -> BenchmarkSpec:
    model_names = _load_model_names(MODEL_LIST_PATH)
    base_prompts = _select_base_prompts(_load_base_prompts(BASE_PROMPT_LIST_PATH))
    if not MODEL_TEMPERATURES:
        raise ValueError("MODEL_TEMPERATURES must contain at least one temperature.")

    conditions = tuple(
        ConditionSpec(
            name=_condition_name(
                base_prompt_label,
                model_name,
                model_temperature,
                temporal_context,
                action_representation,
                failure_awareness,
                scoring_awareness,
            ),
            system_prompt=base_prompt,
            tags=(f"base_prompt:{base_prompt_label}",),
            controller_knobs=ControllerKnobs(
                state_representation=STATE_REPRESENTATION,
                action_representation=action_representation,
                temporal_context=temporal_context,
                failure_awareness=failure_awareness,
                scoring_awareness=scoring_awareness,
                llm=LLMGenerationConfig(
                    model=model_name,
                    temperature=model_temperature,
                    timeout_seconds=MODEL_TIMEOUT_SECONDS,
                    first_call_timeout_seconds=MODEL_FIRST_CALL_TIMEOUT_SECONDS,
                    keep_alive=MODEL_KEEP_ALIVE,
                ),
            ),
        )
        for model_name in model_names
        for base_prompt_label, base_prompt in base_prompts
        for model_temperature in MODEL_TEMPERATURES
        for action_representation in ACTION_REPRESENTATIONS
        for temporal_context in TEMPORAL_CONTEXTS
        for failure_awareness in FAILURE_AWARENESSES
        for scoring_awareness in SCORING_AWARENESSES
    )

    return BenchmarkSpec(
        name="focused_7b_model_sweep",
        controller_name="llm",
        default_system_prompt=_default_llm_system_prompt(),
        missions=(_hover_mission(),),
        conditions=conditions,
        root_seeds=ROOT_SEEDS,
        repeats=REPEATS,
        max_time=MAX_TIME,
        notes=(
            "Expanded Release_Sweep follow-up across 7B release/model variants. "
            "Uses lean_nudge only; absolute vs DELTA actions; history vs "
            "no-history context; derived telemetry; two seeds; temperature 0.0; "
            "and failure/scoring awareness disabled."
        ),
    )


def main() -> None:
    spec = make_benchmark_spec()
    run_result, metrics_result, aggregation_result = run_and_summarize_benchmark(
        spec,
        output_root=OUTPUT_ROOT,
        record_videos=RECORD_VIDEOS,
    )

    print(f"Benchmark: {spec.name}")
    print(f"Output directory: {run_result.output_dir}")
    print(f"Executions CSV: {run_result.executions_csv_path}")
    print(f"Metrics CSV: {metrics_result.metrics_csv_path}")
    print(f"Summary CSV: {aggregation_result.summary_csv_path}")


if __name__ == "__main__":
    main()
