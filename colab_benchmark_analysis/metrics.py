from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


ALTITUDE_DEFICIT_THRESHOLD_M = 0.05
DOWNWARD_VELOCITY_THRESHOLD_MPS = 0.05
THRUST_CHANGE_THRESHOLD_N = 0.05
HOVER_THRUST_N = 5.0


@dataclass(frozen=True)
class TraceMetricConfig:
    altitude_deficit_threshold_m: float = ALTITUDE_DEFICIT_THRESHOLD_M
    downward_velocity_threshold_mps: float = DOWNWARD_VELOCITY_THRESHOLD_MPS
    thrust_change_threshold_n: float = THRUST_CHANGE_THRESHOLD_N
    hover_thrust_n: float = HOVER_THRUST_N
    min_regression_samples: int = 8


def _nan() -> float:
    return float("nan")


def _as_finite_array(values: Any) -> np.ndarray:
    if not isinstance(values, list):
        return np.asarray([], dtype=float)

    try:
        array = np.asarray(values, dtype=float)
    except (TypeError, ValueError):
        return np.asarray([], dtype=float)

    if array.ndim != 1:
        array = array.reshape(-1)
    return array


def _finite_stats(values: np.ndarray) -> tuple[float, float, float]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return _nan(), _nan(), _nan()
    return (
        float(np.mean(finite)),
        float(np.std(finite, ddof=0)),
        float(np.max(finite) - np.min(finite)),
    )


def _finite_diffs(values: np.ndarray) -> np.ndarray:
    if values.size < 2:
        return np.asarray([], dtype=float)
    diffs = np.diff(values)
    return diffs[np.isfinite(diffs)]


def _aligned_arrays(*arrays: np.ndarray) -> tuple[np.ndarray, ...]:
    if not arrays:
        return ()
    length = min((array.size for array in arrays), default=0)
    return tuple(array[:length] for array in arrays)


def _world_v_z_from_body_velocity(
    v_x_body: np.ndarray,
    v_y_body: np.ndarray,
    v_z_body: np.ndarray,
    roll: np.ndarray,
    pitch: np.ndarray,
) -> np.ndarray:
    """Return world-frame vertical velocity from body-frame velocity and attitude."""

    return (
        -np.sin(pitch) * v_x_body
        + np.cos(pitch) * np.sin(roll) * v_y_body
        + np.cos(pitch) * np.cos(roll) * v_z_body
    )


def _sign_flip_rate(*channels: np.ndarray) -> float:
    possible = 0
    flips = 0

    for channel in channels:
        finite = channel[np.isfinite(channel)]
        if finite.size < 2:
            continue

        signs = np.sign(finite)
        nonzero_pair = (signs[1:] != 0) & (signs[:-1] != 0)
        possible += int(np.sum(nonzero_pair))
        flips += int(np.sum(nonzero_pair & (signs[1:] != signs[:-1])))

    if possible == 0:
        return _nan()
    return float(flips / possible)


def _first_urgent_response_lag(
    urgent: np.ndarray,
    fz_delta: np.ndarray,
    thrust_change_threshold_n: float,
) -> float:
    if urgent.size == 0 or not bool(np.any(urgent)):
        return _nan()

    starts = np.flatnonzero(urgent & np.concatenate(([True], ~urgent[:-1])))
    if starts.size == 0:
        return _nan()

    start = int(starts[0])
    end = start
    while end < urgent.size and urgent[end]:
        end += 1

    response_steps = np.flatnonzero(
        fz_delta[start:end] > thrust_change_threshold_n,
    )
    if response_steps.size == 0:
        return _nan()
    return float(int(response_steps[0]))


def _regression_metrics(
    f_z_cmd: np.ndarray,
    altitude_deficit: np.ndarray,
    downward_velocity: np.ndarray,
    min_samples: int,
) -> dict[str, float]:
    f_z_cmd, altitude_deficit, downward_velocity = _aligned_arrays(
        f_z_cmd,
        altitude_deficit,
        downward_velocity,
    )
    finite = (
        np.isfinite(f_z_cmd)
        & np.isfinite(altitude_deficit)
        & np.isfinite(downward_velocity)
    )
    if int(np.sum(finite)) < min_samples:
        return {
            "response_regression_n": float(np.sum(finite)),
            "response_altitude_deficit_slope": _nan(),
            "response_downward_velocity_slope": _nan(),
            "response_slope_sign_ok": _nan(),
        }

    y = f_z_cmd[finite]
    x = np.column_stack(
        [
            np.ones_like(y),
            altitude_deficit[finite],
            downward_velocity[finite],
        ],
    )
    coefficients, *_ = np.linalg.lstsq(x, y, rcond=None)
    altitude_slope = float(coefficients[1])
    downward_velocity_slope = float(coefficients[2])
    return {
        "response_regression_n": float(len(y)),
        "response_altitude_deficit_slope": altitude_slope,
        "response_downward_velocity_slope": downward_velocity_slope,
        "response_slope_sign_ok": float(
            altitude_slope > 0.0 and downward_velocity_slope > 0.0,
        ),
    }


def extract_basic_trial_metrics(payload: dict[str, Any]) -> dict[str, Any]:
    """Reconstruct core trial metrics from a result JSON payload."""

    trial = payload.get("trial") if isinstance(payload.get("trial"), dict) else {}
    runtime_config = (
        payload.get("runtime_config")
        if isinstance(payload.get("runtime_config"), dict)
        else {}
    )
    result = payload.get("result") if isinstance(payload.get("result"), dict) else {}
    log = result.get("log") if isinstance(result.get("log"), dict) else {}
    sim_log = log.get("sim_log") if isinstance(log.get("sim_log"), dict) else {}
    mission_log = (
        log.get("mission_log") if isinstance(log.get("mission_log"), dict) else {}
    )
    time = _as_finite_array(log.get("time"))

    condition_knobs = (
        trial.get("controller_knobs")
        if isinstance(trial.get("controller_knobs"), dict)
        else {}
    )
    llm_knobs = (
        condition_knobs.get("llm") if isinstance(condition_knobs.get("llm"), dict) else {}
    )
    prompt_knobs = (
        trial.get("prompt_evolution_knobs")
        if isinstance(trial.get("prompt_evolution_knobs"), dict)
        else {}
    )
    prompt_llm = (
        prompt_knobs.get("llm") if isinstance(prompt_knobs.get("llm"), dict) else {}
    )
    seeds = (
        runtime_config.get("seeds")
        if isinstance(runtime_config.get("seeds"), dict)
        else {}
    )
    mission = trial.get("mission") if isinstance(trial.get("mission"), dict) else {}

    final_distance = _nan()
    p_x = _as_finite_array(sim_log.get("p_x"))
    p_y = _as_finite_array(sim_log.get("p_y"))
    p_z = _as_finite_array(sim_log.get("p_z"))
    target_x = _as_finite_array(mission_log.get("p_x"))
    target_y = _as_finite_array(mission_log.get("p_y"))
    target_z = _as_finite_array(mission_log.get("p_z"))
    if min(p_x.size, p_y.size, p_z.size, target_x.size, target_y.size, target_z.size) > 0:
        final_values = np.asarray(
            [
                target_x[-1] - p_x[-1],
                target_y[-1] - p_y[-1],
                target_z[-1] - p_z[-1],
            ],
            dtype=float,
        )
        if np.all(np.isfinite(final_values)):
            final_distance = float(np.linalg.norm(final_values))

    max_speed = _nan()
    mean_speed = _nan()
    v_x = _as_finite_array(sim_log.get("v_x"))
    v_y = _as_finite_array(sim_log.get("v_y"))
    v_z = _as_finite_array(sim_log.get("v_z"))
    v_x, v_y, v_z = _aligned_arrays(v_x, v_y, v_z)
    if v_x.size > 0:
        speed = np.sqrt(v_x**2 + v_y**2 + v_z**2)
        speed = speed[np.isfinite(speed)]
        if speed.size > 0:
            max_speed = float(np.max(speed))
            mean_speed = float(np.mean(speed))

    trace_metrics = extract_trace_metrics(payload)

    return {
        "benchmark_id": trial.get("benchmark_id"),
        "benchmark_name": trial.get("benchmark_name"),
        "controller_name": trial.get("controller_name"),
        "condition_id": trial.get("condition_id"),
        "condition_name": trial.get("condition_name"),
        "mission_name": mission.get("name"),
        "mission_type": mission.get("mission_type"),
        "root_seed": trial.get("root_seed", seeds.get("root_seed")),
        "simulator_seed": seeds.get("simulator_seed"),
        "mission_seed": seeds.get("mission_seed"),
        "repeat_index": trial.get("repeat_index"),
        "max_time": trial.get("max_time"),
        "terminal_state": result.get("state"),
        "success": result.get("state") == "SUCCESS",
        "score": result.get("score"),
        "duration": float(time[-1]) if time.size else 0.0,
        "num_steps": int(time.size),
        "final_distance_to_target": final_distance,
        "max_speed": max_speed,
        "mean_speed": mean_speed,
        "active_command_fraction": trace_metrics.get("active_command_fraction_trace"),
        "controller_model": llm_knobs.get("model"),
        "controller_temperature": llm_knobs.get("temperature"),
        "prompt_designer_model": prompt_llm.get("model"),
        "prompt_designer_temperature": prompt_llm.get("temperature"),
        "prompt_evolution_enabled": prompt_knobs.get("enabled"),
        "state_representation": condition_knobs.get("state_representation"),
        "action_representation": condition_knobs.get("action_representation"),
        "temporal_context": condition_knobs.get("temporal_context"),
        "failure_awareness": condition_knobs.get("failure_awareness"),
        "scoring_awareness": condition_knobs.get("scoring_awareness"),
        "cache_size": prompt_knobs.get("cache_size"),
        "example_selection": prompt_knobs.get("example_selection"),
        "rewrite_aggressiveness": prompt_knobs.get("rewrite_aggressiveness"),
        "objective_framing": prompt_knobs.get("objective_framing"),
    }


def extract_trace_metrics(
    payload_or_log: dict[str, Any],
    config: TraceMetricConfig | None = None,
) -> dict[str, float]:
    """Compute command-variability and urgent-climb response metrics."""

    config = config or TraceMetricConfig()
    if "result" in payload_or_log:
        result = payload_or_log.get("result")
        log = result.get("log") if isinstance(result, dict) else {}
    else:
        log = payload_or_log

    if not isinstance(log, dict):
        log = {}

    sim_log = log.get("sim_log") if isinstance(log.get("sim_log"), dict) else {}
    mission_log = log.get("mission_log") if isinstance(log.get("mission_log"), dict) else {}
    controller_log = (
        log.get("controller_log")
        if isinstance(log.get("controller_log"), dict)
        else {}
    )

    f_z_cmd = _as_finite_array(controller_log.get("f_z_cmd"))
    tau_x = _as_finite_array(controller_log.get("tau_x_cmd"))
    tau_y = _as_finite_array(controller_log.get("tau_y_cmd"))
    tau_z = _as_finite_array(controller_log.get("tau_z_cmd"))

    fz_mean, fz_std, fz_range = _finite_stats(f_z_cmd)
    fz_diffs = _finite_diffs(f_z_cmd)
    fz_total_variation = float(np.sum(np.abs(fz_diffs))) if fz_diffs.size else 0.0
    fz_step_variability = (
        float(np.mean(np.abs(fz_diffs))) if fz_diffs.size else 0.0
    )

    tau_x, tau_y, tau_z = _aligned_arrays(tau_x, tau_y, tau_z)
    if tau_x.size:
        torque_norm = np.sqrt(tau_x**2 + tau_y**2 + tau_z**2)
        torque_norm = torque_norm[np.isfinite(torque_norm)]
    else:
        torque_norm = np.asarray([], dtype=float)
    torque_mean, torque_std, _ = _finite_stats(torque_norm)
    torque_max = float(np.max(torque_norm)) if torque_norm.size else _nan()
    if tau_x.size >= 2:
        torque_delta = np.column_stack(
            [np.diff(tau_x), np.diff(tau_y), np.diff(tau_z)],
        )
        finite_delta = np.all(np.isfinite(torque_delta), axis=1)
        torque_variation = np.linalg.norm(torque_delta[finite_delta], axis=1)
        torque_total_variation = float(np.sum(torque_variation))
    else:
        torque_total_variation = 0.0

    active_command_fraction = _nan()
    fz_active, tx_active, ty_active, tz_active = _aligned_arrays(
        f_z_cmd,
        tau_x,
        tau_y,
        tau_z,
    )
    if fz_active.size:
        torque_active_norm = np.sqrt(tx_active**2 + ty_active**2 + tz_active**2)
        active = (
            (np.abs(fz_active) >= 0.01)
            | (torque_active_norm >= 0.01)
        )
        active = active[np.isfinite(fz_active) & np.isfinite(torque_active_norm)]
        if active.size:
            active_command_fraction = float(np.mean(active))

    p_z = _as_finite_array(sim_log.get("p_z"))
    v_z = _as_finite_array(sim_log.get("v_z"))
    target_z = _as_finite_array(mission_log.get("p_z"))
    p_z, v_z, target_z, f_z_cmd = _aligned_arrays(p_z, v_z, target_z, f_z_cmd)
    if f_z_cmd.size:
        fz_delta = np.concatenate(([0.0], np.diff(f_z_cmd)))
    else:
        fz_delta = np.asarray([], dtype=float)

    if p_z.size:
        altitude_deficit = target_z - p_z
        downward_velocity = -v_z
        finite_response = (
            np.isfinite(altitude_deficit)
            & np.isfinite(v_z)
            & np.isfinite(f_z_cmd)
        )
        urgent = (
            finite_response
            & (altitude_deficit > config.altitude_deficit_threshold_m)
            & (v_z < -config.downward_velocity_threshold_mps)
        )
    else:
        altitude_deficit = np.asarray([], dtype=float)
        downward_velocity = np.asarray([], dtype=float)
        urgent = np.asarray([], dtype=bool)

    urgent_count = int(np.sum(urgent))
    total_steps = int(len(urgent))
    if urgent_count:
        urgent_deltas = fz_delta[urgent]
        urgent_fz = f_z_cmd[urgent]
        urgent_fz_increase_rate = float(
            np.mean(urgent_deltas > config.thrust_change_threshold_n),
        )
        urgent_fz_wrong_way_rate = float(
            np.mean(urgent_deltas < -config.thrust_change_threshold_n),
        )
        urgent_fz_above_hover_rate = float(urgent_fz.mean() > config.hover_thrust_n)
        urgent_fz_above_hover_rate = float(
            np.mean(urgent_fz > config.hover_thrust_n),
        )
        urgent_fz_delta_mean = float(np.mean(urgent_deltas))
        urgent_first_response_lag_steps = _first_urgent_response_lag(
            urgent,
            fz_delta,
            config.thrust_change_threshold_n,
        )
    else:
        urgent_fz_increase_rate = _nan()
        urgent_fz_wrong_way_rate = _nan()
        urgent_fz_above_hover_rate = _nan()
        urgent_fz_delta_mean = _nan()
        urgent_first_response_lag_steps = _nan()

    metrics = {
        "trace_step_count": float(total_steps),
        "trace_missing_fz_cmd": float(f_z_cmd.size == 0),
        "fz_cmd_mean": fz_mean,
        "fz_cmd_std": fz_std,
        "fz_cmd_range": fz_range,
        "fz_total_variation": fz_total_variation,
        "fz_step_variability": fz_step_variability,
        "torque_cmd_norm_mean": torque_mean,
        "torque_cmd_norm_std": torque_std,
        "torque_cmd_norm_max": torque_max,
        "torque_total_variation": torque_total_variation,
        "command_sign_flip_rate": _sign_flip_rate(tau_x, tau_y, tau_z),
        "active_command_fraction_trace": active_command_fraction,
        "urgent_climb_step_count": float(urgent_count),
        "urgent_climb_fraction": (
            float(urgent_count / total_steps) if total_steps else _nan()
        ),
        "urgent_fz_increase_rate": urgent_fz_increase_rate,
        "urgent_fz_wrong_way_rate": urgent_fz_wrong_way_rate,
        "urgent_fz_above_hover_rate": urgent_fz_above_hover_rate,
        "urgent_fz_delta_mean": urgent_fz_delta_mean,
        "urgent_first_response_lag_steps": urgent_first_response_lag_steps,
    }
    metrics.update(
        _regression_metrics(
            f_z_cmd,
            altitude_deficit,
            downward_velocity,
            config.min_regression_samples,
        ),
    )
    return metrics


def extract_trace_frame(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one row per logged step for plotting aggregate/full traces."""

    trial = payload.get("trial") if isinstance(payload.get("trial"), dict) else {}
    result = payload.get("result") if isinstance(payload.get("result"), dict) else {}
    log = result.get("log") if isinstance(result.get("log"), dict) else {}
    sim_log = log.get("sim_log") if isinstance(log.get("sim_log"), dict) else {}
    mission_log = log.get("mission_log") if isinstance(log.get("mission_log"), dict) else {}
    controller_log = (
        log.get("controller_log")
        if isinstance(log.get("controller_log"), dict)
        else {}
    )

    time = _as_finite_array(log.get("time"))
    p_z = _as_finite_array(sim_log.get("p_z"))
    v_x_body = _as_finite_array(sim_log.get("v_x"))
    v_y_body = _as_finite_array(sim_log.get("v_y"))
    v_z_body = _as_finite_array(sim_log.get("v_z"))
    roll = _as_finite_array(sim_log.get("roll"))
    pitch = _as_finite_array(sim_log.get("pitch"))
    f_z_cmd = _as_finite_array(controller_log.get("f_z_cmd"))
    tau_x = _as_finite_array(controller_log.get("tau_x_cmd"))
    tau_y = _as_finite_array(controller_log.get("tau_y_cmd"))
    tau_z = _as_finite_array(controller_log.get("tau_z_cmd"))
    target_z = _as_finite_array(mission_log.get("p_z"))
    arrays = _aligned_arrays(
        time,
        p_z,
        v_x_body,
        v_y_body,
        v_z_body,
        roll,
        pitch,
        f_z_cmd,
        tau_x,
        tau_y,
        tau_z,
        target_z,
    )
    if not arrays:
        return []

    (
        time,
        p_z,
        v_x_body,
        v_y_body,
        v_z_body,
        roll,
        pitch,
        f_z_cmd,
        tau_x,
        tau_y,
        tau_z,
        target_z,
    ) = arrays
    v_z_world = _world_v_z_from_body_velocity(
        v_x_body,
        v_y_body,
        v_z_body,
        roll,
        pitch,
    )
    rows: list[dict[str, Any]] = []
    for idx in range(len(time)):
        altitude_error = target_z[idx] - p_z[idx]
        torque_norm = np.sqrt(tau_x[idx] ** 2 + tau_y[idx] ** 2 + tau_z[idx] ** 2)
        tilt_abs = np.sqrt(roll[idx] ** 2 + pitch[idx] ** 2)
        rows.append(
            {
                "time_index": idx,
                "time": float(time[idx]),
                "p_z": float(p_z[idx]),
                "target_z": float(target_z[idx]),
                "altitude_error": float(altitude_error),
                "v_x_body": float(v_x_body[idx]),
                "v_y_body": float(v_y_body[idx]),
                "v_z": float(v_z_body[idx]),
                "v_z_body": float(v_z_body[idx]),
                "v_z_world": float(v_z_world[idx]),
                "roll": float(roll[idx]),
                "pitch": float(pitch[idx]),
                "tilt_abs": float(tilt_abs),
                "f_z_cmd": float(f_z_cmd[idx]),
                "torque_norm_cmd": float(torque_norm),
                "score": result.get("score"),
                "terminal_state": result.get("state"),
                "benchmark_name": trial.get("benchmark_name"),
                "condition_name": trial.get("condition_name"),
            },
        )
    return rows
