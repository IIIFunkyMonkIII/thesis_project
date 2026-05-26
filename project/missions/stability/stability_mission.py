from project.missions.base_class import Mission, MissionTarget
import numpy as np

class StabilityMission(Mission):
    def __init__(
        self,
        hover_point: np.ndarray,
        score:float=10,
        position_tolerance: float = 0.5,
        speed_tolerance: float = 0.15,
        hold_time: float = 1.0,
        dt: float = 0.04,
    ):
        super().__init__(score)
        self.hover_point:MissionTarget = MissionTarget(
            pos=hover_point,
            dir=None
            )
        self.step_scores = []
        self.completed = False

        self.r_pos = 1
        self.v_ref = 0.4
        self.position_tolerance = position_tolerance
        self.speed_tolerance = speed_tolerance
        self.hold_time = hold_time
        self.dt = dt
        self.hold_steps = 0
        self.required_hold_steps = max(1, int(np.ceil(hold_time / dt)))

    def evaluate_progress(self, pos, vel, **kwargs):
        d = np.linalg.norm(pos - self.hover_point.pos)
        speed = np.linalg.norm(vel)

        s_pos = max(0.0, 1.0 - d / self.r_pos)
        s_vel = max(0.0, 1.0 - speed / self.v_ref)

        step_score = 0.7 * s_pos + 0.3 * s_vel
        self.step_scores.append(step_score)
        self.score = float(np.mean(self.step_scores))

        within_hover_window = (
            d <= self.position_tolerance and
            speed <= self.speed_tolerance
        )

        if within_hover_window:
            self.hold_steps += 1
            if self.hold_steps >= self.required_hold_steps:
                self.completed = True
        else:
            self.hold_steps = 0

    def get_target(self) -> MissionTarget | None:
        if self.completed:
            return None
        return self.hover_point

    def get_score(self) -> float:
        return self.score   
