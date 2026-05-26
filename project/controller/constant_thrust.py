from __future__ import annotations

import numpy as np

from project.controller.base_class import BaseController, ControlObservation
from project.drone.data_transfer_objects import DroneCommand
from project.drone.log import DroneControllerStep


class Controller(BaseController):
    """Open-loop controller that sends constant vertical force and zero torque."""

    def __init__(self, f_z: float = 5.0):
        self.f_z = float(f_z)
        self.variables_to_log = ["constant_f_z"]

    @property
    def constant_f_z(self) -> float:
        return self.f_z

    def get_log_keys(self) -> list[str]:
        return self.variables_to_log

    def get_color(self) -> list[float]:
        return [0.4, 0.4, 0.4]

    def reset(self) -> None:
        pass

    def compute(
        self,
        observation: ControlObservation,
    ) -> tuple[DroneCommand, DroneControllerStep]:
        cmd = DroneCommand(0.0, 0.0, 0.0, self.f_z)
        return cmd, self.dump_data(
            np.array([cmd.tau_x, cmd.tau_y, cmd.tau_z], dtype=float),
            cmd.f_z,
        )

    def dump_data(
        self,
        torque_cmd: np.ndarray,
        force_cmd: float,
    ) -> DroneControllerStep:
        return DroneControllerStep(
            torque_commands=torque_cmd,
            force_command=force_cmd,
            controller_specific_data={
                "constant_f_z": self.f_z,
            },
            output_valid=True,
            output_error=None,
            raw_response=None,
            parse_strategy="constant_thrust",
        )
