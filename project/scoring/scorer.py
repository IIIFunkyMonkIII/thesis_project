from project.missions.waypoint.waypoint_mission import Mission
from project.drone.state import DroneState
from project.drone.log import DroneLog
import numpy as np

class Scorer:
    def __init__(self) -> None:
        self.score = 0.0

    def _score_state(self, state:DroneState):
        match state:
            case DroneState.SUCCESS:
                return 100

            case DroneState.TIMEOUT:
                return -5

            case (
                DroneState.DISREGARDED_MISSION
                | DroneState.OUT_OF_BOUNDS
                | DroneState.CRASHED
                | DroneState.GROUNDED
                | DroneState.FLIPPED
            ):
                return -15

            case DroneState.INACTIVE:
                return -25

            case DroneState.INVALID_OUTPUT:
                return -100

            case _:
                return 0
            
    def _add_bonuses_and_penalites(self, log:DroneLog):
        score = 0.0

        controller_log = log.controller_log
        sim_log = log.sim_log
        mission_log = log.mission_log

        if len(controller_log.f_z_cmd) == 0:
            return score

        f_z_cmd = np.asarray(controller_log.f_z_cmd, dtype=float)
        tau_x_cmd = np.asarray(controller_log.tau_x_cmd, dtype=float)
        tau_y_cmd = np.asarray(controller_log.tau_y_cmd, dtype=float)
        tau_z_cmd = np.asarray(controller_log.tau_z_cmd, dtype=float)

        cmd_norm = np.abs(f_z_cmd) + np.sqrt(tau_x_cmd**2 + tau_y_cmd**2 + tau_z_cmd**2)

        pos = np.column_stack([sim_log.p_x, sim_log.p_y, sim_log.p_z])
        targets = np.column_stack([mission_log.p_x, mission_log.p_y, mission_log.p_z])
        position_error = np.linalg.norm(targets - pos, axis=1)

        vel = np.column_stack([sim_log.v_x, sim_log.v_y, sim_log.v_z])
        speed = np.linalg.norm(vel, axis=1)

        far_from_target = position_error > 0.75
        near_zero_command = cmd_norm < 0.05
        passive_steps = int(np.sum(far_from_target & near_zero_command))
        score -= 0.1 * passive_steps

        active_steps = int(np.sum(cmd_norm > 0.05))
        if active_steps > 20:
            score += 5.0

        settled_steps = int(np.sum((position_error < 0.25) & (speed < 0.25)))
        if settled_steps > 10:
            score += min(10.0, 0.1 * settled_steps)

        if len(cmd_norm) > 1:
            delta_f = np.abs(np.diff(f_z_cmd))
            delta_tau = np.sqrt(
                np.diff(tau_x_cmd)**2 +
                np.diff(tau_y_cmd)**2 +
                np.diff(tau_z_cmd)**2
            )
            score -= min(5.0, 0.05 * float(np.sum(delta_f + delta_tau)))

        return score
    
    def mission_score(self, mission:Mission):
        return

    def get_score(self, mission: Mission, state:DroneState, log:DroneLog):
        total_score = 0

        total_score += mission.get_score()
        total_score += self._score_state(state)
        total_score += self._add_bonuses_and_penalites(log)

        return total_score
