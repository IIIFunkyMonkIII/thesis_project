from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class DroneKinematics:
    pos: np.ndarray  # (3,)
    rpy: np.ndarray  # (3,)
    vel: np.ndarray  # (3,)

@dataclass(frozen=True)
class DroneCommand():
    tau_x:float
    tau_y:float
    tau_z:float
    f_z:float

@dataclass(frozen=True)
class DroneDummyCommand(DroneCommand):
    tau_x:float = 0
    tau_y:float = 0
    tau_z:float = 0
    f_z:float = 0
