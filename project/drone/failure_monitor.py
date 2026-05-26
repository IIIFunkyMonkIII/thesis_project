from project.drone.data_transfer_objects import DroneCommand
from project.drone.data_transfer_objects import DroneKinematics
from project.drone.state import DroneState
from project.missions.waypoint.waypoint_mission import MissionTarget
from collections import deque
import numpy as np

class DroneFailureMonitor:
    def __init__(self):
        self.buffer_size = 10
        self.kinematics_buffer:deque[DroneKinematics] = deque(maxlen=self.buffer_size)
        self.passive_window_size = 5
        self.command_buffer:deque[float] = deque(maxlen=self.passive_window_size)
        self.controller_has_started = False
        DUMMY_WAYPOINT = MissionTarget(
                            pos=np.array([0,0,0]),
                            dir=np.array([0,0,0])
                        )
        self.target = DUMMY_WAYPOINT

        self.inactive_vel = 0.001
        self.inactive_tol = 0.1
        self.inactive_command_threshold = 0.25
        self.inactive_target_distance = 0.2

        self.flip_angle_limit = np.pi / 2
        self.crash_tol = 0.2
        self.min_crash_speed = 1.0
        self.min_vertical_crash_speed = 0.5
        self.min_crash_descent_fraction = 0.5

        self.grounded_window_size = 5
        self.grounded_tol = 0.08
        self.min_grounded_target_height_gap = 0.2
        self.max_grounded_recovery_speed = 0.15

        self.max_waypoint_distance_divergence = 1
        self.min_waypoint_heading_recovery = 0.3

    def check_sim_failure(
        self,
        kinematics:DroneKinematics,
        target:MissionTarget,
        command: DroneCommand | None = None,
    ) -> DroneState|None:
        if not np.array_equal(target.pos, self.target.pos):
            self.target = target
            self.kinematics_buffer.clear()
            self.command_buffer.clear()

        self.kinematics_buffer.appendleft(kinematics)
        if command is not None:
            command_magnitude = self._command_magnitude(command)
            self.command_buffer.appendleft(command_magnitude)
            if command_magnitude > self.inactive_command_threshold:
                self.controller_has_started = True

        current_kin = self.kinematics_buffer[0]

        #Inactivity check
        if not self.controller_has_started and len(self.kinematics_buffer) >= self.buffer_size:
            old_kin = self.kinematics_buffer[-1]

            is_inactive = (
                np.linalg.norm(current_kin.vel) <= self.inactive_vel and 
                np.linalg.norm(old_kin.vel) <= self.inactive_vel and
                np.linalg.norm(current_kin.pos-old_kin.pos) <= self.inactive_tol
            )

            if is_inactive:
                return DroneState.INACTIVE

        if self._is_passive_controller(target):
            return DroneState.INACTIVE

        if self._is_flipped(current_kin.rpy):
            return DroneState.FLIPPED
                        
        #Crash check
        v = current_kin.vel
        speed = np.linalg.norm(v)
        downward_fraction = max(0.0, -v[2] / speed) if speed > 1e-8 else 0.0

        is_crash = (
            current_kin.pos[2] <= self.crash_tol and
            speed >= self.min_crash_speed and
            -v[2] >= self.min_vertical_crash_speed and
            downward_fraction >= self.min_crash_descent_fraction
        )

        if is_crash:
            return DroneState.CRASHED

        if self._is_grounded(target):
            return DroneState.GROUNDED
        
        #Mission adherence check
        if self._is_deviating(target):
            return DroneState.DISREGARDED_MISSION
    
    def _is_deviating(self, target):
        if len(self.kinematics_buffer) < self.buffer_size:
            return False
        
        if target.dir is None:
            return False

        current_kin = self.kinematics_buffer[0]
        old_kin = self.kinematics_buffer[-1]

        # Distance trend
        #Might have to chagne this to a mean progression across the buffer
        #Snapshot is vunrable to stutters and slow maneuvers.
        old_dist = np.linalg.norm(old_kin.pos - target.pos)
        current_dist = np.linalg.norm(current_kin.pos - target.pos)
        distance_change = current_dist - old_dist   # positive = worse

        # Directional alignment trend
        d_norm = np.linalg.norm(target.dir)
        if d_norm < 1e-6:
            return False

        d = target.dir / d_norm

        old_speed = np.linalg.norm(old_kin.vel)
        current_speed = np.linalg.norm(current_kin.vel)

        old_align = np.dot(old_kin.vel / old_speed, d) if old_speed > 1e-6 else -1.0
        current_align = np.dot(current_kin.vel / current_speed, d) if current_speed > 1e-6 else -1.0

        heading_improvement = current_align - old_align

        is_deviating = (
            distance_change >= self.max_waypoint_distance_divergence and
            heading_improvement <= self.min_waypoint_heading_recovery
        )

        return is_deviating

    def _command_magnitude(self, command: DroneCommand) -> float:
        torque_norm = float(np.linalg.norm([command.tau_x, command.tau_y, command.tau_z]))
        return abs(command.f_z) + torque_norm

    def _is_passive_controller(self, target: MissionTarget) -> bool:
        if self.controller_has_started:
            return False

        if len(self.command_buffer) < self.passive_window_size:
            return False

        current_kin = self.kinematics_buffer[0]
        distance_to_target = float(np.linalg.norm(current_kin.pos - target.pos))

        if distance_to_target < self.inactive_target_distance:
            return False

        return max(self.command_buffer) <= self.inactive_command_threshold

    def _is_flipped(self, rpy: np.ndarray) -> bool:
        roll = abs(float(rpy[0]))
        pitch = abs(float(rpy[1]))
        return roll >= self.flip_angle_limit or pitch >= self.flip_angle_limit

    def _is_grounded(self, target: MissionTarget) -> bool:
        if len(self.kinematics_buffer) < self.grounded_window_size:
            return False

        current_kin = self.kinematics_buffer[0]
        target_height_gap = float(target.pos[2] - current_kin.pos[2])
        if target_height_gap < self.min_grounded_target_height_gap:
            return False

        recent_kinematics = list(self.kinematics_buffer)[: self.grounded_window_size]

        if any(float(kin.pos[2]) > self.grounded_tol for kin in recent_kinematics):
            return False

        max_upward_velocity = max(float(kin.vel[2]) for kin in recent_kinematics)
        if max_upward_velocity > self.max_grounded_recovery_speed:
            return False

        return True

    def validate_controller_output(self, output: DroneCommand) -> DroneState|None:
        values = np.array(
            [output.tau_x, output.tau_y, output.tau_z, output.f_z],
            dtype=float,
        )

        if not np.all(np.isfinite(values)):
            return DroneState.INVALID_OUTPUT

        return None
