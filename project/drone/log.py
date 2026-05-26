import numpy as np
from dataclasses import dataclass
from project.missions.waypoint.waypoint_mission import MissionTarget

@dataclass(frozen=True)
class DroneSimStep():
    pos: np.ndarray        # (3,)
    rpy: np.ndarray        # (3,)
    linvel: np.ndarray     # (3,)
    angvel: np.ndarray     # (3,)
    pos_markers: np.ndarray  # (6,)
    torques: np.ndarray     # (3,) (tau_x,tau_y,tau_z)
    force:float             #fz

@dataclass(frozen=True)
class DroneControllerStep():
    torque_commands: np.ndarray #(3,) tau_x_cmd, tau_y_cmd, tau_z_cmd
    force_command: float #f_z_cmd
    controller_specific_data: dict[str, object]
    output_valid: bool = True
    output_error: str | None = None
    raw_response: str | None = None
    parse_strategy: str | None = None

class DroneSimData:
    def __init__(self):
        self.p_x:list[float] = []
        self.p_y:list[float] = []
        self.p_z:list[float] = []

        self.yaw:list[float] = []
        self.pitch:list[float] = []
        self.roll:list[float] = []

        self.v_x:list[float] = []
        self.v_y:list[float] = []
        self.v_z:list[float] = []

        self.w_x:list[float] = []
        self.w_y:list[float] = []
        self.w_z:list[float] = []

        self.tau_x:list[float] = []
        self.tau_y:list[float] = []
        self.tau_z:list[float] = []

        self.f_z:list[float] = []

        self.tau_x_cmd:list[float] = []
        self.tau_y_cmd:list[float] = []
        self.tau_z_cmd:list[float] = []

        self.f_z_cmd:list[float] = []

        self.pos_markers = []
    
    def log_sim_data(self, step:DroneSimStep):
            self.p_x.append(step.pos[0])
            self.p_y.append(step.pos[1])
            self.p_z.append(step.pos[2])
            self.yaw.append(step.rpy[2])
            self.pitch.append(step.rpy[1])
            self.roll.append(step.rpy[0])
            self.v_x.append(step.linvel[0])
            self.v_y.append(step.linvel[1])
            self.v_z.append(step.linvel[2])
            self.w_x.append(step.angvel[0])
            self.w_y.append(step.angvel[1])
            self.w_z.append(step.angvel[2])
            self.pos_markers.append(step.pos_markers)
            self.tau_x.append(step.torques[0])
            self.tau_y.append(step.torques[1])
            self.tau_z.append(step.torques[2])
            self.f_z.append(step.force)

class DroneControllerData:
    def __init__(self, log_keys:list[str]|None):
        self.reset(log_keys)

    def reset(self, log_keys:list[str]|None):
        self.tau_x_cmd:list[float] = []
        self.tau_y_cmd:list[float] = []
        self.tau_z_cmd:list[float] = []

        self.f_z_cmd:list[float] = []
        self.output_valid:list[bool] = []
        self.output_error:list[str | None] = []
        self.raw_response:list[str | None] = []
        self.parse_strategy:list[str | None] = []

        self.log_keys:list[str]|None = log_keys
        self.controller_specific_log = {}

        if log_keys is not None:
            for key in log_keys:
                if key in self.controller_specific_log:
                    raise ValueError(f"Duplicate log field: {key}")
                self.controller_specific_log[key] = []

    def log_controller_data(self, controller_data: DroneControllerStep):
            if self.log_keys is not None:    
                for key in self.log_keys:
                    data = controller_data.controller_specific_data[key]
                    self.controller_specific_log[key].append(data)

            self.tau_x_cmd.append(controller_data.torque_commands[0])
            self.tau_y_cmd.append(controller_data.torque_commands[1])
            self.tau_z_cmd.append(controller_data.torque_commands[2])

            self.f_z_cmd.append(controller_data.force_command)
            self.output_valid.append(controller_data.output_valid)
            self.output_error.append(controller_data.output_error)
            self.raw_response.append(controller_data.raw_response)
            self.parse_strategy.append(controller_data.parse_strategy)

class DroneMissionData:
    def __init__(self):
        self.reset()

    def reset(self):
        self.p_x:list[float] = []
        self.p_y:list[float] = []
        self.p_z:list[float] = []

        self.dir_x:list[float] = []
        self.dir_y:list[float] = []
        self.dir_z:list[float] = []

    def log_mission_data(self, mission_data: MissionTarget ):
        self.p_x.append(mission_data.pos[0])
        self.p_y.append(mission_data.pos[1])
        self.p_z.append(mission_data.pos[2])

        if mission_data.dir is None:
            self.dir_x.append(np.nan)
            self.dir_y.append(np.nan)
            self.dir_z.append(np.nan)
        else:
            self.dir_x.append(mission_data.dir[0])
            self.dir_y.append(mission_data.dir[1])
            self.dir_z.append(mission_data.dir[2])

@dataclass 
class MetaLog:
    max_time:float|None
    simulator_seed:int|None = None

class DroneLog:
    def __init__(self, log_keys=None):
        self.meta_log: MetaLog|None = None
        self.reset(log_keys) 

    def reset(self, log_keys: list[str]|None):
        self.time = []
        self.sim_log = DroneSimData()
        self.controller_log = DroneControllerData(log_keys)
        self.mission_log = DroneMissionData()
        self.terminal_controller_data: DroneControllerStep | None = None

    def log_data(self,time:float, sim_data: DroneSimStep, controller_data: DroneControllerStep, mission_data:MissionTarget):
        self.time.append(time)
        self.sim_log.log_sim_data(sim_data)
        self.controller_log.log_controller_data(controller_data)
        self.mission_log.log_mission_data(mission_data)

    def log_terminal_controller_data(self, controller_data: DroneControllerStep):
        self.terminal_controller_data = controller_data

    def set_meta_data(self, max_time:float|None, simulator_seed:int|None = None):
        self.meta_log = MetaLog(max_time, simulator_seed)
