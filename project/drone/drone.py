import numpy as np
from project.controller.base_class import BaseController
from project.drone.log import DroneLog
from project.drone.state import DroneState
from project.drone.failure_monitor import DroneFailureMonitor
from project.missions.waypoint.waypoint_mission import Mission
from project.scoring.scorer import Scorer

class DroneModel:
    def __init__(self, 
                 id:int,  
                 name:str, 
                 joint_map:dict, 
                 link_map:dict,
                 module=None):
        
        self.id:int = id
        self.name:str = name
        self.color:np.ndarray|None = None
        self.joint_map:dict = joint_map
        self.link_map:dict = link_map    
        self.module = module

        self.u = np.zeros(4)
        self.links = []

    def set_actuation(self, tau, f_z):
        self.u[0:2] = tau
        self.u[3] = f_z 

    def set_links(self, links):
        self.links = links
        
class DroneAgent:
    def __init__(self, controller:BaseController, model:DroneModel, mission: Mission):
        self.state: DroneState = DroneState.ACTIVE

        self.controller:BaseController = controller
        self.model:DroneModel = model
        
        self.mission: Mission = mission
        self.scorer = Scorer()

        self.log_keys = controller.get_log_keys()
        self.log = DroneLog(self.log_keys)

        self.failure_monitor = DroneFailureMonitor()

        self.running = True
        self.errors = []
    
    def get_name(self):
        return self.model.name
    
    def try_set_state(self, state:DroneState):
        if self.state is DroneState.ACTIVE:
            self.state = state

    def get_state(self):
        return self.state
    
    def is_active(self) -> bool:
        return self.state == DroneState.ACTIVE
    
    def get_target(self):
        return self.mission.get_target()
    
    def evaluate_mission_progress(self, pos, vel):
        self.mission.evaluate_progress(pos, vel)
    
    def get_score(self):
        score = self.scorer.get_score(
            self.mission,
            self.state,
            self.log
        )

        return score
    
    def reset(self, mission:Mission):
        self.state: DroneState = DroneState.ACTIVE
        
        self.controller.reset()
        self.mission = mission
            
        self.scorer = Scorer()

        self.log_keys = self.controller.get_log_keys()
        self.log = DroneLog(self.log_keys)

        self.failure_monitor = DroneFailureMonitor()

        self.running = True
        self.errors = []