from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import json
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict

from project.benchmarking.config import (
    LLMGenerationConfig,
    default_controller_llm_config,
)
from project.benchmarking.spec import (
    ActionRepresentation,
    FailureAwareness,
    ScoringAwareness,
    StateRepresentation,
    TemporalContext,
)
from project.controller.base_class import BaseController, ControlObservation
from project.drone.data_transfer_objects import DroneCommand
from project.drone.failure_monitor import DroneFailureMonitor
from project.drone.log import DroneControllerStep


RAW_TELEMETRY_SPECIFICATION = {
    "dt": "timestep in seconds",
    "pos_a": "marker A position in WORLD frame, meters, array length 3",
    "pos_b": "marker B position in WORLD frame, meters, array length 3",
    "pos_target": "target position in WORLD frame, meters, array length 3",
    "dir_target": (
        "desired travel direction in WORLD frame, array length 3, "
        "may be null and may be non-normalized"
    ),
}

ERROR_BASED_TELEMETRY_SPECIFICATION = {
    "dt": "timestep in seconds",
    "rpy_body": "body attitude as [roll, pitch, yaw] in radians, array length 3",
    "w_body": "body angular velocity in BODY frame, radians per second, array length 3",
    "pos_error_world": (
        "position error in WORLD frame computed as pos_target - p_center_world, "
        "meters, array length 3"
    ),
    "v_error_world": (
        "velocity error in WORLD frame computed as desired_velocity - estimated_velocity, "
        "with desired_velocity = 0, meters per second, array length 3"
    ),
    "distance_to_target": "Euclidean distance to the target, meters",
    "z_error": "vertical position error in meters",
    "vz_error": "vertical velocity error in meters per second",
    "dir_target_unit": (
        "normalized desired travel direction in WORLD frame, array length 3, "
        "or null if dir_target is null or invalid"
    ),
    "heading_error_to_dir_target": (
        "signed horizontal-plane angle from current body +X heading toward dir_target_unit, "
        "radians, or null if dir_target has no valid horizontal component"
    ),
}

DERIVED_TELEMETRY_SPECIFICATION = {
    "dt": "timestep in seconds",
    "p_center_world": "drone center position in WORLD frame, meters, array length 3",
    "v_center_world": "drone center velocity in WORLD frame, meters per second, array length 3",
    "rpy_body": "body attitude as [roll, pitch, yaw] in radians, array length 3",
    "w_body": "body angular velocity in BODY frame, radians per second, array length 3",
    "body_x_world": "body +X direction in WORLD frame, unit vector, array length 3",
    "body_z_world": "body +Z direction in WORLD frame, unit vector, array length 3",
    "pos_error_world": (
        "position error in WORLD frame computed as pos_target - p_center_world, "
        "meters, array length 3"
    ),
    "v_error_world": (
        "velocity error in WORLD frame computed as desired_velocity - v_center_world, "
        "with desired_velocity = 0, meters per second, array length 3"
    ),
    "distance_to_target": "Euclidean distance to the target, meters",
    "z_error": "vertical position error in meters",
    "vz_error": "vertical velocity error in meters per second",
    "dir_target_unit": (
        "normalized desired travel direction in WORLD frame, array length 3, "
        "or null if dir_target is null or invalid"
    ),
    "heading_error_to_dir_target": (
        "signed horizontal-plane angle from current body +X heading toward dir_target_unit, "
        "radians, or null if dir_target has no valid horizontal component"
    ),
    "tilt_angle": "angle between body +Z and world +Z, radians",
}

TELEMETRY_SPECIFICATIONS = {
    StateRepresentation.RAW: RAW_TELEMETRY_SPECIFICATION,
    StateRepresentation.ERROR_BASED: ERROR_BASED_TELEMETRY_SPECIFICATION,
    StateRepresentation.DERIVED: DERIVED_TELEMETRY_SPECIFICATION,
}


@dataclass(frozen=True)
class TelemetryState:
    dt: float
    pos_a: np.ndarray
    pos_b: np.ndarray
    pos_target: np.ndarray
    dir_target: np.ndarray | None
    dir_target_unit: np.ndarray | None
    marker_center_world: np.ndarray
    marker_velocity_world: np.ndarray
    marker_body_x_world: np.ndarray
    sim_pos_world: np.ndarray
    sim_rpy_body: np.ndarray
    sim_v_body: np.ndarray
    sim_w_body: np.ndarray
    sim_velocity_world: np.ndarray
    sim_body_x_world: np.ndarray
    sim_body_z_world: np.ndarray


@dataclass(frozen=True)
class TelemetryHistoryFrame:
    telemetry_state: TelemetryState
    command_sent: DroneCommand


def normalize_or_zero(vec: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norm = np.linalg.norm(vec)
    if not np.isfinite(norm) or norm <= eps:
        return np.zeros_like(vec, dtype=float)
    return vec / norm


def normalize_or_none(vec: np.ndarray | None, eps: float = 1e-8) -> np.ndarray | None:
    if vec is None:
        return None

    norm = np.linalg.norm(vec)
    if not np.isfinite(norm) or norm <= eps:
        return None
    return vec / norm


def rotation_body_in_world_from_rpy(rpy: np.ndarray) -> np.ndarray:
    roll, pitch, yaw = np.asarray(rpy, dtype=float)

    cr = np.cos(roll)
    sr = np.sin(roll)
    cp = np.cos(pitch)
    sp = np.sin(pitch)
    cy = np.cos(yaw)
    sy = np.sin(yaw)

    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=float,
    )


def tilt_angle_from_body_z(body_z_world: np.ndarray) -> float:
    return float(np.arccos(np.clip(body_z_world[2], -1.0, 1.0)))


def heading_error_to_dir_target(
    body_x_world: np.ndarray,
    dir_target_unit: np.ndarray | None,
) -> float | None:
    if dir_target_unit is None:
        return None

    body_heading = normalize_or_none(np.array([body_x_world[0], body_x_world[1], 0.0]))
    target_heading = normalize_or_none(
        np.array([dir_target_unit[0], dir_target_unit[1], 0.0]),
    )
    if body_heading is None or target_heading is None:
        return None

    cross_z = np.cross(body_heading, target_heading)[2]
    dot = float(np.clip(np.dot(body_heading, target_heading), -1.0, 1.0))
    return float(np.arctan2(cross_z, dot))


def _as_float_list(vec: np.ndarray) -> list[float]:
    return np.asarray(vec, dtype=float).tolist()


def build_telemetry_state(
    observation: ControlObservation,
    telemetry_buffer_states: list[TelemetryState],
) -> TelemetryState:
    pos_markers = np.asarray(observation.pos_markers, dtype=float)
    pos_a = pos_markers[0:3]
    pos_b = pos_markers[3:6]
    pos_target = np.asarray(observation.pos_target, dtype=float)
    dir_target = None if observation.dir_target is None else np.asarray(observation.dir_target, dtype=float)

    marker_center_world = 0.5 * (pos_a + pos_b)
    marker_body_x_world = normalize_or_zero(pos_a - pos_b)
    dir_target_unit = normalize_or_none(dir_target)

    dt = float(observation.dt)
    if telemetry_buffer_states and np.isfinite(dt) and dt > 1e-8:
        prev_center = telemetry_buffer_states[-1].marker_center_world
        marker_velocity_world = (marker_center_world - prev_center) / dt
    else:
        marker_velocity_world = np.zeros(3, dtype=float)

    sim_pos_world = np.asarray(observation.sim_pos, dtype=float)
    sim_rpy_body = np.asarray(observation.sim_rpy, dtype=float)
    sim_v_body = np.asarray(observation.sim_v_body, dtype=float)
    sim_w_body = np.asarray(observation.sim_w_body, dtype=float)

    rotation_body_in_world = rotation_body_in_world_from_rpy(sim_rpy_body)
    sim_velocity_world = rotation_body_in_world @ sim_v_body
    sim_body_x_world = rotation_body_in_world[:, 0]
    sim_body_z_world = rotation_body_in_world[:, 2]

    return TelemetryState(
        dt=dt,
        pos_a=pos_a,
        pos_b=pos_b,
        pos_target=pos_target,
        dir_target=dir_target,
        dir_target_unit=dir_target_unit,
        marker_center_world=marker_center_world,
        marker_velocity_world=marker_velocity_world,
        marker_body_x_world=marker_body_x_world,
        sim_pos_world=sim_pos_world,
        sim_rpy_body=sim_rpy_body,
        sim_v_body=sim_v_body,
        sim_w_body=sim_w_body,
        sim_velocity_world=sim_velocity_world,
        sim_body_x_world=sim_body_x_world,
        sim_body_z_world=sim_body_z_world,
    )


def project_telemetry_state(
    telemetry_state: TelemetryState,
    state_representation: StateRepresentation,
) -> dict[str, object]:
    if state_representation == StateRepresentation.RAW:
        return {
            "dt": telemetry_state.dt,
            "pos_a": _as_float_list(telemetry_state.pos_a),
            "pos_b": _as_float_list(telemetry_state.pos_b),
            "pos_target": _as_float_list(telemetry_state.pos_target),
            "dir_target": (
                None
                if telemetry_state.dir_target is None
                else _as_float_list(telemetry_state.dir_target)
            ),
        }

    if state_representation == StateRepresentation.ERROR_BASED:
        pos_error_world = telemetry_state.pos_target - telemetry_state.marker_center_world
        v_error_world = -telemetry_state.marker_velocity_world
        return {
            "dt": telemetry_state.dt,
            "rpy_body": _as_float_list(telemetry_state.sim_rpy_body),
            "w_body": _as_float_list(telemetry_state.sim_w_body),
            "pos_error_world": _as_float_list(pos_error_world),
            "v_error_world": _as_float_list(v_error_world),
            "distance_to_target": float(np.linalg.norm(pos_error_world)),
            "z_error": float(pos_error_world[2]),
            "vz_error": float(v_error_world[2]),
            "dir_target_unit": (
                None
                if telemetry_state.dir_target_unit is None
                else _as_float_list(telemetry_state.dir_target_unit)
            ),
            "heading_error_to_dir_target": heading_error_to_dir_target(
                telemetry_state.marker_body_x_world,
                telemetry_state.dir_target_unit,
            ),
        }

    if state_representation == StateRepresentation.DERIVED:
        pos_error_world = telemetry_state.pos_target - telemetry_state.sim_pos_world
        v_error_world = -telemetry_state.sim_velocity_world
        return {
            "dt": telemetry_state.dt,
            "p_center_world": _as_float_list(telemetry_state.sim_pos_world),
            "v_center_world": _as_float_list(telemetry_state.sim_velocity_world),
            "rpy_body": _as_float_list(telemetry_state.sim_rpy_body),
            "w_body": _as_float_list(telemetry_state.sim_w_body),
            "body_x_world": _as_float_list(telemetry_state.sim_body_x_world),
            "body_z_world": _as_float_list(telemetry_state.sim_body_z_world),
            "pos_error_world": _as_float_list(pos_error_world),
            "v_error_world": _as_float_list(v_error_world),
            "distance_to_target": float(np.linalg.norm(pos_error_world)),
            "z_error": float(pos_error_world[2]),
            "vz_error": float(v_error_world[2]),
            "dir_target_unit": (
                None
                if telemetry_state.dir_target_unit is None
                else _as_float_list(telemetry_state.dir_target_unit)
            ),
            "heading_error_to_dir_target": heading_error_to_dir_target(
                telemetry_state.sim_body_x_world,
                telemetry_state.dir_target_unit,
            ),
            "tilt_angle": tilt_angle_from_body_z(telemetry_state.sim_body_z_world),
        }

    raise ValueError(f"Unsupported state representation: {state_representation!r}")


class TelemetryBuffer:
    def __init__(self, window_size: int):
        self.window_size = window_size
        self.telemetry_buffer = deque(maxlen=window_size)

    def add(self, telemetry_state: TelemetryState):
        self.telemetry_buffer.append(telemetry_state)

    def clear(self):
        self.telemetry_buffer.clear()

    def get_frames(self):
        return list(self.telemetry_buffer)


def _command_to_dict(command: DroneCommand) -> dict[str, float]:
    return {
        "tau_x": float(command.tau_x),
        "tau_y": float(command.tau_y),
        "tau_z": float(command.tau_z),
        "f_z": float(command.f_z),
    }


def create_user_message(
    current_telemetry: TelemetryState,
    telemetry_buffer_frames: list[TelemetryHistoryFrame],
    state_representation: StateRepresentation,
    action_representation: ActionRepresentation,
    previous_command: DroneCommand,
    mission_type: str | None = None,
    mission_objective: str | None = None,
) -> str:
    message = {
        "mission": {
            "type": mission_type,
            "objective": mission_objective,
        },
        "telemetry_frame_description": TELEMETRY_SPECIFICATIONS[state_representation],
        "action_contract": build_action_contract(
            action_representation,
            previous_command,
        ),
        "current_telemetry": project_telemetry_state(
            current_telemetry,
            state_representation,
        ),
    }

    history = []
    for i, frame in enumerate(telemetry_buffer_frames):
        history.append(
            {
                "step": i,
                "command_sent": _command_to_dict(frame.command_sent),
                **project_telemetry_state(frame.telemetry_state, state_representation),
            },
        )
    message["history"] = history

    return json.dumps(message)


class AbsoluteOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tau_x: float
    tau_y: float
    tau_z: float
    f_z: float


class DeltaOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    delta_tau_x: float
    delta_tau_y: float
    delta_tau_z: float
    delta_f_z: float


def build_action_contract(
    action_representation: ActionRepresentation,
    previous_command: DroneCommand,
) -> dict[str, object]:
    if action_representation == ActionRepresentation.ABSOLUTE:
        return {
            "mode": "absolute",
            "description": "Output the absolute body-frame wrench command for this step.",
            "output_schema": {
                "tau_x": "number",
                "tau_y": "number",
                "tau_z": "number",
                "f_z": "number",
            },
        }

    if action_representation == ActionRepresentation.DELTA:
        return {
            "mode": "delta",
            "description": (
                "Output the change to add to previous_command. The controller "
                "will send previous_command + delta_command to the simulator."
            ),
            "previous_command": _command_to_dict(previous_command),
            "output_schema": {
                "delta_tau_x": "number",
                "delta_tau_y": "number",
                "delta_tau_z": "number",
                "delta_f_z": "number",
            },
        }

    raise ValueError(f"Unsupported action representation: {action_representation!r}")


def build_action_contract_prompt(action_representation: ActionRepresentation) -> str:
    if action_representation == ActionRepresentation.ABSOLUTE:
        return """Runtime action contract:
- Return exactly one JSON object with exactly these keys:
{"tau_x": number, "tau_y": number, "tau_z": number, "f_z": number}
- These values are the absolute body-frame wrench command for this step.
- Output JSON only: no prose, no markdown, no extra keys.
- All values must be finite numbers."""

    if action_representation == ActionRepresentation.DELTA:
        return """Runtime action contract:
- The user message contains action_contract.previous_command.
- Return exactly one JSON object with exactly these keys:
{"delta_tau_x": number, "delta_tau_y": number, "delta_tau_z": number, "delta_f_z": number}
- These values are added to previous_command to produce the body-frame wrench command sent this step.
- Output JSON only: no prose, no markdown, no extra keys.
- All values must be finite numbers."""

    raise ValueError(f"Unsupported action representation: {action_representation!r}")


def build_failure_awareness_contract_prompt(
    failure_awareness: FailureAwareness,
) -> str:
    if failure_awareness == FailureAwareness.UNAWARE:
        return ""

    if failure_awareness == FailureAwareness.AWARE:
        monitor = DroneFailureMonitor()
        return f"""Runtime failure-awareness contract:
- The benchmark can terminate with failure states when the controller behavior is unsafe, passive, invalid, or inconsistent with the mission.
- INVALID_OUTPUT: any command value is missing, non-numeric, NaN, or infinite.
- INACTIVE: before the controller has ever sent a meaningful command, the drone can be marked inactive if it barely moves over the monitor window, or if it is far from the target and the command magnitude stays passive.
- Passive-command threshold: abs(f_z) + norm([tau_x, tau_y, tau_z]) <= {monitor.inactive_command_threshold:g} for {monitor.passive_window_size} recent controller steps while target distance is at least {monitor.inactive_target_distance:g} m. Once any command exceeds this threshold, later passive windows are allowed to run to crash, timeout, or another terminal state.
- CRASHED: the drone is near the ground, moving fast, and descending. Current crash checks include altitude <= {monitor.crash_tol:g} m, speed >= {monitor.min_crash_speed:g} m/s, downward speed >= {monitor.min_vertical_crash_speed:g} m/s, and downward motion fraction >= {monitor.min_crash_descent_fraction:g}.
- GROUNDED: the drone remains near the ground while the target is above it, without enough upward recovery velocity.
- FLIPPED: roll or pitch reaches about {monitor.flip_angle_limit:g} radians.
- DISREGARDED_MISSION: on directional waypoint missions, the drone can fail if distance to target grows and heading recovery does not improve.
- OUT_OF_BOUNDS: the simulator marks failure if the drone leaves the allowed world bounds.
- TIMEOUT is not an invalid-output failure, but usually means the controller failed to reach the mission goal before max_time.
- To avoid these failures, keep commands finite, avoid passive near-zero thrust when far from target, recover altitude before aggressive lateral motion, and preserve upright attitude."""

    raise ValueError(f"Unsupported failure awareness: {failure_awareness!r}")


def build_scoring_awareness_contract_prompt(
    scoring_awareness: ScoringAwareness,
) -> str:
    if scoring_awareness == ScoringAwareness.UNAWARE:
        return ""

    if scoring_awareness == ScoringAwareness.AWARE:
        return """Runtime scoring-awareness contract:
- The final benchmark score is mission progress score + terminal-state score + shaping bonuses/penalties.
- Terminal-state score: SUCCESS +100; TIMEOUT -5; DISREGARDED_MISSION, OUT_OF_BOUNDS, CRASHED, GROUNDED, or FLIPPED -15; INACTIVE -25; INVALID_OUTPUT -100.
- Mission progress score depends on the mission. Stability/hover rewards staying near the hover point with low speed. Waypoint missions reward progress through waypoints.
- Passive-command shaping penalty: -0.1 per step where distance to target > 0.75 m and command norm < 0.05.
- Active-command shaping bonus: +5.0 if command norm > 0.05 for more than 20 steps.
- Settling shaping bonus: up to +10.0, as 0.1 per settled step, after more than 10 steps where position error < 0.25 m and speed < 0.25 m/s.
- Smoothness shaping penalty: up to -5.0 based on 0.05 * sum(abs(delta_f_z) + norm(delta_tau)) across consecutive commands.
- Command norm is abs(f_z) + norm([tau_x, tau_y, tau_z]).
- Optimize first for mission success and valid finite commands, then for stable settling near the target, active non-passive control when far away, and smooth command changes."""

    raise ValueError(f"Unsupported scoring awareness: {scoring_awareness!r}")


def build_system_prompt(
    policy_prompt: str,
    action_representation: ActionRepresentation,
    failure_awareness: FailureAwareness,
    scoring_awareness: ScoringAwareness,
) -> str:
    prompt_parts = [
        policy_prompt.rstrip(),
        build_action_contract_prompt(action_representation),
    ]
    failure_contract = build_failure_awareness_contract_prompt(failure_awareness)
    if failure_contract:
        prompt_parts.append(failure_contract)
    scoring_contract = build_scoring_awareness_contract_prompt(scoring_awareness)
    if scoring_contract:
        prompt_parts.append(scoring_contract)
    return "\n\n".join(prompt_parts)


def output_schema_for_action_representation(
    action_representation: ActionRepresentation,
) -> dict[str, Any]:
    if action_representation == ActionRepresentation.ABSOLUTE:
        return AbsoluteOutput.model_json_schema()
    if action_representation == ActionRepresentation.DELTA:
        return DeltaOutput.model_json_schema()
    raise ValueError(f"Unsupported action representation: {action_representation!r}")


def _extract_first_json_object(raw_content: str) -> str:
    start_index = raw_content.find("{")
    if start_index < 0:
        raise json.JSONDecodeError("No JSON object found in response.", raw_content, 0)

    depth = 0
    in_string = False
    escape_next = False
    for index in range(start_index, len(raw_content)):
        character = raw_content[index]

        if escape_next:
            escape_next = False
            continue

        if character == "\\" and in_string:
            escape_next = True
            continue

        if character == '"':
            in_string = not in_string
            continue

        if in_string:
            continue

        if character == "{":
            depth += 1
        elif character == "}":
            depth -= 1
            if depth == 0:
                return raw_content[start_index : index + 1]

    raise json.JSONDecodeError("Unterminated JSON object in response.", raw_content, start_index)


def load_response_json(raw_content: str) -> tuple[dict[str, Any], str]:
    try:
        payload = json.loads(raw_content)
        strategy = "direct_json"
    except json.JSONDecodeError:
        payload = json.loads(_extract_first_json_object(raw_content))
        strategy = "extracted_json_object"

    if not isinstance(payload, dict):
        raise ValueError("LLM response JSON must be an object.")

    return payload, strategy


def parse_llm_response(
    response: dict,
    action_representation: ActionRepresentation,
    previous_command: DroneCommand,
) -> DroneCommand:
    if action_representation == ActionRepresentation.ABSOLUTE:
        out = AbsoluteOutput.model_validate(response)
        return DroneCommand(out.tau_x, out.tau_y, out.tau_z, out.f_z)

    if action_representation == ActionRepresentation.DELTA:
        out = DeltaOutput.model_validate(response)
        return DroneCommand(
            previous_command.tau_x + out.delta_tau_x,
            previous_command.tau_y + out.delta_tau_y,
            previous_command.tau_z + out.delta_tau_z,
            previous_command.f_z + out.delta_f_z,
        )

    raise ValueError(f"Unsupported action representation: {action_representation!r}")


def command_is_finite(cmd: DroneCommand) -> bool:
    values = np.array([cmd.tau_x, cmd.tau_y, cmd.tau_z, cmd.f_z], dtype=float)
    return bool(np.all(np.isfinite(values)))


def _chat(*, timeout_seconds: float | None = None, **kwargs: Any) -> Any:
    if timeout_seconds is None:
        from ollama import chat

        return chat(**kwargs)

    from ollama import Client

    return Client(timeout=timeout_seconds).chat(**kwargs)


def warm_up_model(llm_config: LLMGenerationConfig) -> None:
    timeout_seconds = (
        llm_config.first_call_timeout_seconds
        if llm_config.first_call_timeout_seconds is not None
        else llm_config.timeout_seconds
    )
    _chat(
        timeout_seconds=timeout_seconds,
        model=llm_config.model,
        messages=[
            {
                "role": "user",
                "content": "Warm up the model. Reply with ok.",
            },
        ],
        options={
            "temperature": 0.0,
        },
        keep_alive=llm_config.keep_alive,
        think=False,
        stream=False,
    )


class Controller(BaseController):
    def __init__(
        self,
        system_prompt: str,
        llm_config: LLMGenerationConfig | None = None,
        temporal_context: TemporalContext = TemporalContext.HISTORY_ENABLED,
        state_representation: StateRepresentation = StateRepresentation.RAW,
        action_representation: ActionRepresentation = ActionRepresentation.ABSOLUTE,
        failure_awareness: FailureAwareness = FailureAwareness.UNAWARE,
        scoring_awareness: ScoringAwareness = ScoringAwareness.UNAWARE,
    ):
        buffer_size = 5
        self.telemetry_buffer = TelemetryBuffer(buffer_size)
        self.command_buffer = deque(maxlen=buffer_size)
        self.previous_command = DroneCommand(0.0, 0.0, 0.0, 0.0)

        self.system_prompt = system_prompt
        self.llm_config = (
            llm_config
            if llm_config is not None
            else default_controller_llm_config()
        )
        self.temporal_context = temporal_context
        self.state_representation = state_representation
        self.action_representation = action_representation
        self.failure_awareness = failure_awareness
        self.scoring_awareness = scoring_awareness
        self.variables_to_log: list[str] = []

    def set_prompt(self, system_prompt: str):
        self.system_prompt = system_prompt

    def get_color(self) -> list[float]:
        return [0.0, 0.1, 0.0]

    def reset(self) -> None:
        self.telemetry_buffer.clear()
        self.command_buffer.clear()
        self.previous_command = DroneCommand(0.0, 0.0, 0.0, 0.0)

    def _get_prompt_history_frames(
        self,
        telemetry_frames: list[TelemetryState],
    ) -> list[TelemetryHistoryFrame]:
        if self.temporal_context == TemporalContext.NO_HISTORY:
            return []
        return [
            TelemetryHistoryFrame(
                telemetry_state=telemetry_state,
                command_sent=command_sent,
            )
            for telemetry_state, command_sent in zip(
                telemetry_frames,
                self.command_buffer,
                strict=False,
            )
        ]

    def _chat_timeout_seconds(self) -> float | None:
        if (
            len(self.telemetry_buffer.get_frames()) == 0
            and self.llm_config.first_call_timeout_seconds is not None
        ):
            return self.llm_config.first_call_timeout_seconds
        return self.llm_config.timeout_seconds

    def compute(
        self,
        observation: ControlObservation,
    ) -> tuple[DroneCommand, DroneControllerStep]:
        telemetry_frames = self.telemetry_buffer.get_frames()
        current_telemetry = build_telemetry_state(observation, telemetry_frames)
        prompt_history_frames = self._get_prompt_history_frames(telemetry_frames)

        output_valid = True
        output_error = None
        raw_response = None
        parse_strategy = None

        try:
            response = _chat(
                timeout_seconds=self._chat_timeout_seconds(),
                model=self.llm_config.model,
                messages=[
                    {
                        "role": "system",
                        "content": build_system_prompt(
                            self.system_prompt,
                            self.action_representation,
                            self.failure_awareness,
                            self.scoring_awareness,
                        ),
                    },
                    {
                        "role": "user",
                        "content": create_user_message(
                            current_telemetry,
                            prompt_history_frames,
                            self.state_representation,
                            self.action_representation,
                            self.previous_command,
                            mission_type=observation.mission_type,
                            mission_objective=observation.mission_objective,
                        ),
                    },
                ],
                options={
                    "temperature": self.llm_config.temperature,
                },
                keep_alive=self.llm_config.keep_alive,
                think=False,
                stream=False,
                format=output_schema_for_action_representation(self.action_representation),
            )
            raw_response = response.message.content or ""
            response_dict, parse_strategy = load_response_json(raw_response)
            cmd = parse_llm_response(
                response_dict,
                self.action_representation,
                self.previous_command,
            )
            if not command_is_finite(cmd):
                raise ValueError("LLM output contained non-finite command values.")
        except Exception as exc:
            cmd = DroneCommand(0.0, 0.0, 0.0, 0.0)
            output_valid = False
            output_error = str(exc)

        self.telemetry_buffer.add(current_telemetry)
        self.command_buffer.append(cmd)
        self.previous_command = cmd

        data = self.dump_data(
            np.array([cmd.tau_x, cmd.tau_y, cmd.tau_z]),
            cmd.f_z,
            output_valid=output_valid,
            output_error=output_error,
            raw_response=raw_response,
            parse_strategy=parse_strategy,
        )

        return cmd, data

    def get_log_keys(self) -> list[str]:
        return self.variables_to_log

    def dump_data(
        self,
        torque_cmd: np.ndarray,
        force_cmd: float,
        output_valid: bool = True,
        output_error: str | None = None,
        raw_response: str | None = None,
        parse_strategy: str | None = None,
    ) -> DroneControllerStep:
        var_to_log = {}
        for var in self.variables_to_log:
            var_to_log[var] = getattr(self, var)

        return DroneControllerStep(
            torque_commands=torque_cmd,
            force_command=force_cmd,
            controller_specific_data=var_to_log,
            output_valid=output_valid,
            output_error=output_error,
            raw_response=raw_response,
            parse_strategy=parse_strategy,
        )
