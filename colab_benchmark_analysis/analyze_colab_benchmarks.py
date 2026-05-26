from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd

try:
    from colab_benchmark_analysis.metrics import (
        extract_basic_trial_metrics,
        extract_trace_frame,
        extract_trace_metrics,
    )
    from colab_benchmark_analysis.plots import generate_all_figures
except ModuleNotFoundError:  # Allows direct execution from this folder.
    from metrics import extract_basic_trial_metrics, extract_trace_frame, extract_trace_metrics
    from plots import generate_all_figures


INPUT_ROOT = Path("benchmark_runs/colab_benchmarks")
OUTPUT_ROOT = Path("colab_benchmark_analysis/outputs")

LABEL_REPLACEMENTS = {
    "absolute_output": "absolute",
    "output_delta_added_onto_previous_input": "delta",
    "action_and_state_history_enabled": "history",
    "no_history": "no history",
    "aware_of_previous_failures": "aware",
    "unaware_of_previous_failures": "unaware",
    "aware_of_how_the_model_is_scored": "aware",
    "unaware_of_scoring_details": "unaware",
    "raw_state_input": "raw",
    "error_based_state_input": "error based",
    "derived_control_input": "derived",
}

NUMERIC_SUMMARY_COLUMNS = [
    "score",
    "duration",
    "num_steps",
    "final_distance_to_target",
    "max_speed",
    "mean_speed",
    "active_command_fraction",
    "wall_duration_seconds",
    "fz_cmd_mean",
    "fz_cmd_std",
    "fz_cmd_range",
    "fz_total_variation",
    "fz_step_variability",
    "torque_cmd_norm_mean",
    "torque_cmd_norm_std",
    "torque_cmd_norm_max",
    "torque_total_variation",
    "command_sign_flip_rate",
    "urgent_climb_step_count",
    "urgent_climb_fraction",
    "urgent_fz_increase_rate",
    "urgent_fz_wrong_way_rate",
    "urgent_fz_above_hover_rate",
    "urgent_fz_delta_mean",
    "urgent_first_response_lag_steps",
    "response_altitude_deficit_slope",
    "response_downward_velocity_slope",
    "response_slope_sign_ok",
]

GROUP_COLUMNS = [
    "benchmark_family",
    "benchmark_name",
    "benchmark_dir",
    "benchmark_dir_name",
    "condition_name",
    "controller_model_label",
    "controller_temperature",
    "base_prompt",
    "action_representation_label",
    "temporal_context_label",
    "failure_awareness_label",
    "scoring_awareness_label",
]


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def discover_benchmark_dirs(input_root: Path) -> list[Path]:
    dirs = []
    for spec_path in sorted(input_root.rglob("spec.json")):
        benchmark_dir = spec_path.parent
        if (benchmark_dir / "executions.csv").exists() or (benchmark_dir / "results").exists():
            dirs.append(benchmark_dir)
    unique: list[Path] = []
    seen: set[Path] = set()
    for path in dirs:
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(resolved)
    return unique


def _benchmark_family(input_root: Path, benchmark_dir: Path) -> str:
    try:
        return benchmark_dir.relative_to(input_root.resolve()).parts[0]
    except ValueError:
        return benchmark_dir.parts[-1]


def _relative_path(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path)


def _benchmark_dir_label(input_root: Path, benchmark_dir: Path) -> str:
    return _relative_path(benchmark_dir, input_root)


def _read_manifest(benchmark_dir: Path) -> dict[str, Any]:
    path = benchmark_dir / "manifest.json"
    return _load_json(path) if path.exists() else {}


def _condition_metadata(spec: dict[str, Any]) -> dict[str, dict[str, Any]]:
    metadata = {}
    for condition in spec.get("conditions", []):
        if not isinstance(condition, dict):
            continue
        name = condition.get("name")
        knobs = condition.get("controller_knobs") or {}
        prompt_knobs = condition.get("prompt_evolution_knobs") or {}
        llm = knobs.get("llm") if isinstance(knobs.get("llm"), dict) else {}
        prompt_llm = (
            prompt_knobs.get("llm")
            if isinstance(prompt_knobs.get("llm"), dict)
            else {}
        )
        tags = condition.get("tags") if isinstance(condition.get("tags"), list) else []
        base_prompt = None
        for tag in tags:
            if isinstance(tag, str) and tag.startswith("base_prompt:"):
                base_prompt = tag.split(":", 1)[1]
                break
        if base_prompt is None and isinstance(name, str):
            base_prompt = name.split("_", 1)[0]

        if name:
            metadata[name] = {
                "controller_model": llm.get("model"),
                "controller_temperature": llm.get("temperature"),
                "prompt_designer_model": prompt_llm.get("model"),
                "prompt_designer_temperature": prompt_llm.get("temperature"),
                "prompt_evolution_enabled": prompt_knobs.get("enabled"),
                "state_representation": knobs.get("state_representation"),
                "action_representation": knobs.get("action_representation"),
                "temporal_context": knobs.get("temporal_context"),
                "failure_awareness": knobs.get("failure_awareness"),
                "scoring_awareness": knobs.get("scoring_awareness"),
                "cache_size": prompt_knobs.get("cache_size"),
                "example_selection": prompt_knobs.get("example_selection"),
                "rewrite_aggressiveness": prompt_knobs.get("rewrite_aggressiveness"),
                "objective_framing": prompt_knobs.get("objective_framing"),
                "base_prompt": base_prompt,
                "condition_tags": ",".join(str(tag) for tag in tags),
            }
    return metadata


def _result_json_paths(benchmark_dir: Path) -> list[Path]:
    results_dir = benchmark_dir / "results"
    if not results_dir.exists():
        return []
    return [
        path
        for path in sorted(results_dir.glob("trial_*.json"))
        if not path.name.endswith(":Zone.Identifier")
    ]


def _read_executions(benchmark_dir: Path) -> pd.DataFrame:
    path = benchmark_dir / "executions.csv"
    if path.exists():
        return pd.read_csv(path)
    json_path = benchmark_dir / "executions.json"
    if json_path.exists():
        payload = _load_json(json_path)
        if isinstance(payload, list):
            return pd.DataFrame(payload)
    return pd.DataFrame()


def _read_trial_metrics(benchmark_dir: Path) -> pd.DataFrame:
    path = benchmark_dir / "trial_metrics.csv"
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


def _trial_id_from_path(path: Path) -> str:
    return path.stem


def _local_result_path(result_path: Any, benchmark_dir: Path) -> str:
    if not isinstance(result_path, str) or not result_path:
        return ""
    filename = Path(result_path).name
    candidate = benchmark_dir / "results" / filename
    return candidate.relative_to(benchmark_dir).as_posix() if candidate.exists() else result_path


def _normalize_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "success"}


def _constant_fz_from_condition(condition_name: Any) -> float:
    if not isinstance(condition_name, str):
        return math.nan
    match = re.search(r"constant_fz_(\d+(?:p\d+)?)", condition_name)
    if match is None:
        return math.nan
    return float(match.group(1).replace("p", "."))


def _add_labels(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    df = df.copy()
    for column in [
        "state_representation",
        "action_representation",
        "temporal_context",
        "failure_awareness",
        "scoring_awareness",
    ]:
        if column in df.columns:
            df[f"{column}_label"] = df[column].replace(LABEL_REPLACEMENTS)
    if "controller_model" in df.columns:
        df["controller_model_label"] = df["controller_model"].fillna("unknown")
    if "base_prompt" not in df.columns:
        df["base_prompt"] = "unknown"
    df["constant_fz"] = df["condition_name"].map(_constant_fz_from_condition)
    return df


def _merge_condition_metadata(
    df: pd.DataFrame,
    condition_metadata: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    if df.empty:
        return df
    metadata_df = (
        pd.DataFrame.from_dict(condition_metadata, orient="index")
        .reset_index()
        .rename(columns={"index": "condition_name"})
    )
    if metadata_df.empty:
        return df
    metadata_columns = [column for column in metadata_df.columns if column != "condition_name"]
    overlap = [column for column in metadata_columns if column in df.columns]
    merged = df.merge(metadata_df, on="condition_name", how="left", suffixes=("", "_spec"))
    for column in overlap:
        spec_column = f"{column}_spec"
        if spec_column in merged.columns:
            merged[column] = merged[column].where(merged[column].notna(), merged[spec_column])
            merged = merged.drop(columns=[spec_column])
    return merged


def _trace_rows_with_trial_metadata(
    payload: dict[str, Any],
    trial_id: str,
    metadata: dict[str, Any],
) -> list[dict[str, Any]]:
    rows = extract_trace_frame(payload)
    for row in rows:
        row.update(metadata)
        row["trial_id"] = trial_id
    return rows


def _json_rows(
    benchmark_dir: Path,
    input_root: Path,
    condition_metadata: dict[str, dict[str, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    metric_rows = []
    trace_rows = []
    benchmark_dir_label = _benchmark_dir_label(input_root, benchmark_dir)
    for path in _result_json_paths(benchmark_dir):
        payload = _load_json(path)
        trial_id = _trial_id_from_path(path)
        basic = extract_basic_trial_metrics(payload)
        trace_metrics = extract_trace_metrics(payload)
        row = {**basic, **trace_metrics}
        row["trial_id"] = trial_id
        row["result_path"] = path.relative_to(benchmark_dir).as_posix()
        row["benchmark_dir"] = benchmark_dir_label
        row["benchmark_dir_name"] = benchmark_dir.name
        row["benchmark_family"] = _benchmark_family(input_root, benchmark_dir)
        metric_rows.append(row)

        trace_metadata = {
            "benchmark_dir": benchmark_dir_label,
            "benchmark_dir_name": benchmark_dir.name,
            "benchmark_family": _benchmark_family(input_root, benchmark_dir),
            "controller_model": row.get("controller_model"),
            "controller_model_label": row.get("controller_model"),
            "base_prompt": condition_metadata.get(row.get("condition_name"), {}).get(
                "base_prompt",
                row.get("base_prompt", "unknown"),
            ),
        }
        trace_rows.extend(_trace_rows_with_trial_metadata(payload, trial_id, trace_metadata))

    return pd.DataFrame(metric_rows), pd.DataFrame(trace_rows)


def load_benchmark(
    benchmark_dir: Path,
    input_root: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    spec = _load_json(benchmark_dir / "spec.json")
    manifest = _read_manifest(benchmark_dir)
    condition_metadata = _condition_metadata(spec)
    json_metrics, trace_rows = _json_rows(benchmark_dir, input_root, condition_metadata)
    csv_metrics = _read_trial_metrics(benchmark_dir)
    executions = _read_executions(benchmark_dir)

    benchmark_family = _benchmark_family(input_root, benchmark_dir)
    benchmark_dir_label = _benchmark_dir_label(input_root, benchmark_dir)
    for df in (csv_metrics, executions):
        if not df.empty:
            df["benchmark_dir"] = benchmark_dir_label
            df["benchmark_dir_name"] = benchmark_dir.name
            df["benchmark_family"] = benchmark_family

    if not csv_metrics.empty:
        if "result_path" in csv_metrics.columns:
            csv_metrics["local_result_path"] = csv_metrics["result_path"].map(
                lambda value: _local_result_path(value, benchmark_dir),
            )
        trace_metric_columns = [
            column
            for column in json_metrics.columns
            if column not in csv_metrics.columns or column == "trial_id"
        ]
        metrics = csv_metrics.merge(
            json_metrics[trace_metric_columns],
            on="trial_id",
            how="left",
        )
    else:
        metrics = json_metrics.copy()

    if not executions.empty and "trial_id" in metrics.columns and "trial_id" in executions.columns:
        execution_columns = [
            column
            for column in [
                "trial_id",
                "started_at",
                "completed_at",
                "wall_duration_seconds",
                "video_path",
            ]
            if column in executions.columns
        ]
        if len(execution_columns) > 1:
            metrics = metrics.merge(
                executions[execution_columns].drop_duplicates("trial_id"),
                on="trial_id",
                how="left",
                suffixes=("", "_execution"),
            )

    metrics = _merge_condition_metadata(metrics, condition_metadata)
    metrics = _add_labels(metrics)
    if "success" in metrics.columns:
        metrics["success"] = metrics["success"].map(_normalize_bool)

    if not trace_rows.empty:
        trace_rows = _add_labels(_merge_condition_metadata(trace_rows, condition_metadata))

    completeness = {
        "benchmark_dir": benchmark_dir_label,
        "benchmark_dir_name": benchmark_dir.name,
        "benchmark_family": benchmark_family,
        "benchmark_name": spec.get("name"),
        "manifest_total_trials": manifest.get("total_trials"),
        "spec_condition_count": len(spec.get("conditions", [])),
        "spec_seed_count": len(spec.get("root_seeds", [])),
        "spec_repeats": spec.get("repeats"),
        "expected_trials_from_spec": (
            len(spec.get("conditions", []))
            * len(spec.get("root_seeds", []))
            * int(spec.get("repeats", 1))
        ),
        "trial_metrics_csv_exists": (benchmark_dir / "trial_metrics.csv").exists(),
        "executions_csv_exists": (benchmark_dir / "executions.csv").exists(),
        "json_result_count": len(_result_json_paths(benchmark_dir)),
        "trial_metric_row_count": int(len(csv_metrics)),
        "execution_row_count": int(len(executions)),
        "loaded_trial_count": int(len(metrics)),
        "missing_fz_trace_count": int(metrics.get("trace_missing_fz_cmd", pd.Series(dtype=float)).fillna(1).sum()),
    }
    return metrics, trace_rows, completeness


def _summary_agg(grouped, numeric_columns: list[str]) -> pd.DataFrame:
    summary = grouped.agg(
        trial_count=("trial_id", "count"),
        success_count=("success", "sum"),
    )
    summary["success_rate"] = summary["success_count"] / summary["trial_count"]
    for column in numeric_columns:
        if column not in grouped.obj.columns:
            continue
        stats = grouped[column].agg(["count", "mean", "std", "median", "min", "max"])
        stats = stats.rename(columns={stat: f"{column}_{stat}" for stat in stats.columns})
        summary = summary.join(stats)
    return summary.reset_index()


def make_condition_summary(trials: pd.DataFrame) -> pd.DataFrame:
    if trials.empty:
        return pd.DataFrame()
    group_columns = [column for column in GROUP_COLUMNS if column in trials.columns]
    numeric_columns = [column for column in NUMERIC_SUMMARY_COLUMNS if column in trials.columns]
    return _summary_agg(trials.groupby(group_columns, dropna=False), numeric_columns)


def make_rescue_response_summary(trials: pd.DataFrame) -> pd.DataFrame:
    if trials.empty:
        return pd.DataFrame()
    group_columns = [
        column
        for column in [
            "benchmark_family",
            "benchmark_name",
            "condition_name",
            "controller_model_label",
            "base_prompt",
            "action_representation_label",
            "temporal_context_label",
        ]
        if column in trials.columns
    ]
    rescue_columns = [
        column
        for column in [
            "urgent_climb_step_count",
            "urgent_climb_fraction",
            "urgent_fz_increase_rate",
            "urgent_fz_wrong_way_rate",
            "urgent_fz_above_hover_rate",
            "urgent_fz_delta_mean",
            "urgent_first_response_lag_steps",
            "response_altitude_deficit_slope",
            "response_downward_velocity_slope",
            "response_slope_sign_ok",
            "fz_step_variability",
            "score",
        ]
        if column in trials.columns
    ]
    return _summary_agg(trials.groupby(group_columns, dropna=False), rescue_columns)


def make_lever_effects(trials: pd.DataFrame) -> pd.DataFrame:
    if trials.empty:
        return pd.DataFrame()
    rows = []
    levers = [
        "controller_model_label",
        "controller_temperature",
        "base_prompt",
        "action_representation_label",
        "temporal_context_label",
        "failure_awareness_label",
        "scoring_awareness_label",
    ]
    metrics = [
        "score",
        "duration",
        "final_distance_to_target",
        "fz_step_variability",
        "urgent_fz_increase_rate",
        "urgent_fz_wrong_way_rate",
    ]
    for benchmark_name, benchmark_df in trials.groupby("benchmark_name", dropna=False):
        for lever in levers:
            if lever not in benchmark_df.columns or benchmark_df[lever].nunique(dropna=True) < 2:
                continue
            grouped = benchmark_df.groupby(lever, dropna=False)
            reference_level = sorted([str(value) for value in grouped.groups.keys()])[0]
            reference_df = grouped.get_group(reference_level)
            reference_means = {
                metric: reference_df[metric].mean()
                for metric in metrics
                if metric in reference_df.columns
            }
            for level, level_df in grouped:
                row = {
                    "benchmark_name": benchmark_name,
                    "lever": lever,
                    "level": level,
                    "reference_level": reference_level,
                    "trial_count": len(level_df),
                }
                for metric in metrics:
                    if metric not in level_df.columns:
                        continue
                    mean_value = level_df[metric].mean()
                    row[f"{metric}_mean"] = mean_value
                    row[f"{metric}_delta_vs_reference"] = (
                        mean_value - reference_means.get(metric, np.nan)
                    )
                rows.append(row)
    return pd.DataFrame(rows)


def run_analysis(input_root: Path, output_root: Path, make_plots: bool = True) -> dict[str, Path]:
    benchmark_dirs = discover_benchmark_dirs(input_root)
    if not benchmark_dirs:
        raise FileNotFoundError(f"No benchmark directories found under {input_root}")

    trial_frames = []
    trace_frames = []
    completeness_rows = []
    for benchmark_dir in benchmark_dirs:
        trials, traces, completeness = load_benchmark(benchmark_dir, input_root)
        trial_frames.append(trials)
        if not traces.empty:
            trace_frames.append(traces)
        completeness_rows.append(completeness)

    all_trials = pd.concat(trial_frames, ignore_index=True) if trial_frames else pd.DataFrame()
    all_traces = pd.concat(trace_frames, ignore_index=True) if trace_frames else pd.DataFrame()
    if "trial_id" in all_trials.columns:
        all_trials = all_trials.drop_duplicates("trial_id", keep="first").reset_index(drop=True)
    if {"trial_id", "time_index"}.issubset(all_traces.columns):
        all_traces = all_traces.drop_duplicates(
            ["trial_id", "time_index"],
            keep="first",
        ).reset_index(drop=True)
    completeness = pd.DataFrame(completeness_rows)
    condition_summary = make_condition_summary(all_trials)
    rescue_summary = make_rescue_response_summary(all_trials)
    lever_effects = make_lever_effects(all_trials)

    tables_dir = output_root / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "trials_enriched": tables_dir / "trials_enriched.csv",
        "condition_summary": tables_dir / "condition_summary.csv",
        "lever_effects": tables_dir / "lever_effects.csv",
        "rescue_response_summary": tables_dir / "rescue_response_summary.csv",
        "data_completeness": tables_dir / "data_completeness.csv",
        "trace_rows": tables_dir / "trace_rows.csv",
    }
    all_trials.to_csv(paths["trials_enriched"], index=False)
    condition_summary.to_csv(paths["condition_summary"], index=False)
    lever_effects.to_csv(paths["lever_effects"], index=False)
    rescue_summary.to_csv(paths["rescue_response_summary"], index=False)
    completeness.to_csv(paths["data_completeness"], index=False)
    all_traces.to_csv(paths["trace_rows"], index=False)

    if make_plots:
        generate_all_figures(all_trials, condition_summary, all_traces, output_root)

    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-root",
        type=Path,
        default=INPUT_ROOT,
        help=f"Colab benchmark root. Default: {INPUT_ROOT}",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=OUTPUT_ROOT,
        help=f"Analysis output root. Default: {OUTPUT_ROOT}",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Write tables only.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = run_analysis(
        args.input_root,
        args.output_root,
        make_plots=not args.no_plots,
    )
    print(f"Input root: {args.input_root}")
    print(f"Output root: {args.output_root}")
    for name, path in paths.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
