from dataclasses import dataclass
from project.drone.log import DroneLog
from project.drone.state import DroneState

@dataclass(frozen=True)
class AgentResult:
    score: float
    state: DroneState
    log: DroneLog