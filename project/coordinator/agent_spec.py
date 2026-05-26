from dataclasses import dataclass
from project.controller.base_class import BaseController
from project.missions.base_class import Mission

@dataclass(frozen=True)
class AgentSpec:
    name:str
    controller:BaseController
    mission:Mission