from abc import ABC, abstractmethod
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class MissionTarget:
    pos : np.ndarray 
    dir : np.ndarray | None

class Mission(ABC):
    def __init__(self, score:float=10) -> None:
        self.max_score = score
        self.score = 0.0

    @abstractmethod
    def evaluate_progress(self, pos, vel, **kwargs):
        pass

    @abstractmethod 
    def get_target(self) -> MissionTarget | None:
        pass

    def get_score(self) -> float:
        return self.score