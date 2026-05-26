from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import numpy as np
from project.drone.data_transfer_objects import DroneCommand
from project.drone.log import DroneControllerStep


@dataclass(frozen=True)
class ControlObservation:
    dt: float
    pos_markers: np.ndarray
    pos_target: np.ndarray
    dir_target: np.ndarray | None
    sim_pos: np.ndarray
    sim_rpy: np.ndarray
    sim_v_body: np.ndarray
    sim_w_body: np.ndarray
    mission_type: str | None = None
    mission_objective: str | None = None


class BaseController(ABC):
    @abstractmethod
    def get_log_keys(self) -> list[str]:
        pass

    @abstractmethod
    def get_color(
        self
    ) -> list[float]:
        pass

    @abstractmethod
    def reset(
        self
    ):
        pass

    @abstractmethod
    def compute(
        self,
        observation: ControlObservation,
    ) -> tuple[DroneCommand, DroneControllerStep]:
        pass

    @abstractmethod
    def dump_data(
        self, 
        torque_cmd: np.ndarray, 
        force_cmd: float
        ) -> DroneControllerStep:
        pass
