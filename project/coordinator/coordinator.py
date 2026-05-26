import project.simulator.simulator as sim
import numpy as np
from project.benchmarking.config import RuntimeSeeds
from project.controller.base_class import BaseController, ControlObservation
from project.recorder import video_recorder as vr
from project.drone.drone import *
from project.missions.waypoint.waypoint_mission import *
from project.drone.log import *
from project.drone.data_transfer_objects import *
from project.coordinator.agent_spec import *
from project.coordinator.agent_result import AgentResult

class Coordinator:
    VIDEO_CLIENT_TIMEOUT_SECONDS = 10.0

    def __init__(self, *, simulator_seed: int | None = None):
        self.dt = 0.04

        if simulator_seed is None:
            simulator_seed = RuntimeSeeds.from_root_seed().simulator_seed

        self.simulator_seed = int(simulator_seed)
        self.simulator = sim.Simulator(seed=self.simulator_seed)

        self.agents:list[DroneAgent] = []
    
    def run(self, max_time=None, videos=None) -> dict[str,AgentResult]:
        video_recorder = vr.VideoRecorder(self.simulator, videos, self.dt) if videos else vr.NullRecorder()
        max_time_steps = 0
        time_step = 0
        loop_error: Exception | None = None

        if videos:
            self.simulator.add_view(
                view_name="back",
                view_type="back",
                wait_for_client_timeout=self.VIDEO_CLIENT_TIMEOUT_SECONDS,
            )

        if max_time is None:
            max_time_steps = None
        else:
            max_time_steps = 1 + int(max_time/self.dt)

        video_recorder.record_start_frame()
        self._set_meta_data(max_time)

        while True:
            try:
                time_step += 1

                if self._failure():
                    break

                targets = self._get_targets()
                #print(waypoints)
                if targets is None:
                    #mission is finished
                    self._end_mission()
                    break

                if max_time_steps and time_step >= max_time_steps:
                    #mission failed ran out of time
                    self._timeout()
                    break

                commands, controller_log = self._get_controller_commands(targets)
                #print("Commands: ", commands)

                sim_log = self.simulator.step(commands)
                kinematics = self._extract_kinematics(sim_log)

                self._log_data(time_step*self.dt, sim_log, controller_log, targets)

                self._evaluate_drone_failure(kinematics, commands)
                #print([agent.state for agent in self.agents])

                self._evaluate_progress(kinematics)

                self.simulator.render()
                video_recorder.capture_frame(time_step, max_time_steps)
                #add of agent data after sim step

                if (max_time_steps is not None) and (time_step == max_time_steps):
                    break
            except Exception as exc:
                print("Error ", exc, " was encountered in the coordinator run loop.")
                loop_error = exc
                break
                
        video_recorder.close_recording()

        if loop_error is not None:
            raise loop_error
        
        #print([agent.get_score() for agent in self.agents])

        return self._dump_agent_results()

    def _get_targets(self) -> dict[str, MissionTarget]|None:
        targets:dict[str, MissionTarget] = {}
        for agent in self.agents:
            name = agent.get_name()
            target = agent.get_target()
            
            if target is None:
                return None
            
            targets[name] = target
            
        return targets

    def _get_controller_commands(self, targets: dict[str, MissionTarget]) -> tuple[dict[str, DroneCommand], dict[str,DroneControllerStep]]:
        commands = {}
        log = {}
        for agent in self.agents:
            if agent.is_active():
                name = agent.get_name()
                drone = self.simulator.get_drone_by_name(name)
                pos_markers = self.simulator.get_sensor_measurements(drone)
                sim_pos, sim_rpy, sim_v_body, sim_w_body = self.simulator.get_state(drone)
                observation = ControlObservation(
                    dt=self.dt,
                    pos_markers=pos_markers,
                    pos_target=targets[name].pos,
                    dir_target=targets[name].dir,
                    sim_pos=sim_pos,
                    sim_rpy=sim_rpy,
                    sim_v_body=sim_v_body,
                    sim_w_body=sim_w_body,
                    mission_type=self._mission_type(agent),
                    mission_objective=self._mission_objective(agent, targets[name]),
                )

                cmd, log_data  = agent.controller.compute(observation)

                invalid_output = None
                if not log_data.output_valid:
                    invalid_output = DroneState.INVALID_OUTPUT
                else:
                    invalid_output = agent.failure_monitor.validate_controller_output(cmd)

                if invalid_output is not None:
                    agent.log.log_terminal_controller_data(log_data)
                    agent.try_set_state(invalid_output)
                    continue

                commands[name] = cmd
                log[name] = log_data

        return commands, log

    def _mission_type(self, agent: DroneAgent) -> str:
        mission_class_name = agent.mission.__class__.__name__
        if mission_class_name == "StabilityMission":
            return "stability"
        if mission_class_name == "WaypointMission":
            return "waypoint"
        return mission_class_name

    def _mission_objective(self, agent: DroneAgent, target: MissionTarget) -> str:
        mission_type = self._mission_type(agent)
        target_position = np.asarray(target.pos, dtype=float).tolist()
        target_direction = (
            None
            if target.dir is None
            else np.asarray(target.dir, dtype=float).tolist()
        )

        if mission_type == "stability":
            return (
                "Hold position near the current hover target with low speed. "
                f"Current target position: {target_position}."
            )

        if mission_type == "waypoint":
            if target_direction is None:
                return (
                    "Move to the current waypoint. "
                    f"Current waypoint position: {target_position}."
                )
            return (
                "Move to the current waypoint and pass it while moving in the "
                "requested direction. "
                f"Current waypoint position: {target_position}. "
                f"Requested direction: {target_direction}."
            )

        return f"Complete the current mission target at position {target_position}."
    
    def _set_meta_data(self, max_time:float|None):
        for agent in self.agents:
            agent.log.set_meta_data(max_time, simulator_seed=self.simulator_seed)

    def _log_data(self, time:float, sim_log:dict[str, DroneSimStep], controller_log:dict[str, DroneControllerStep], targets:dict[str, MissionTarget]):
        for agent in self.agents:
            if agent.is_active():
                name = agent.get_name()
                sim_data = sim_log[name]
                controller_data = controller_log[name]
                mission_data = targets[name]

                agent.log.log_data(
                    time=time,
                    sim_data=sim_data,
                    controller_data=controller_data,
                    mission_data=mission_data
                )

    def _extract_kinematics(self, sim_log:dict[str, DroneSimStep]) -> dict[str, DroneKinematics]:
        kinematics:dict[str, DroneKinematics] = {}
        for agent in self.agents:
            name = agent.get_name()
            data = sim_log[name]
            
            kin_obj = DroneKinematics(
                pos=data.pos,
                rpy=data.rpy,
                vel=data.linvel
            )

            kinematics[name] = kin_obj

        return kinematics
            
    def _evaluate_progress(self, kinematics:dict[str, DroneKinematics]):
        for agent in self.agents:
            if agent.is_active():
                name = agent.get_name()
                kin = kinematics[name]

                agent.evaluate_mission_progress(
                    pos=kin.pos,
                    vel=kin.vel
                )

    def _evaluate_drone_failure(self, kinematics:dict[str, DroneKinematics], commands:dict[str, DroneCommand]):
        for agent in self.agents:
            if agent.is_active():
                name = agent.get_name()
                kin = kinematics[name]
                target = agent.get_target()
                command = commands.get(name)

                if self.simulator.is_out_of_bounds(kin.pos):
                    agent.try_set_state(DroneState.OUT_OF_BOUNDS)
                    continue

                #scilent failure if get waypoint fails. Needs fix
                failure = None
                if target is not None:
                    failure = agent.failure_monitor.check_sim_failure(kin, target, command)

                if failure is not None:
                    agent.try_set_state(failure)

    def _failure(self):
        return not any(agent.is_active() for agent in self.agents)

    def _timeout(self):
        for agent in self.agents:
            agent.try_set_state(DroneState.TIMEOUT)

    def _end_mission(self):
        for agent in self.agents:
            agent.try_set_state(DroneState.SUCCESS)

    def _dump_agent_results(self)->dict[str, AgentResult]:
        results:dict[str, AgentResult] = {}
        for agent in self.agents:
            name = agent.get_name()
            result:AgentResult = AgentResult(
                score=agent.get_score(),
                state=agent.get_state(),
                log=agent.log
            ) 

            results[name] = result

        return results
    
    def add_agent(self, name:str, controller:BaseController, mission: Mission):  
        model = self.simulator.add_drone(name, controller.get_color())
        
        if model is not None:
            self.agents.append(DroneAgent(controller, model, mission))
            self.simulator.reset()
        else:
            raise ValueError(f"Failed to initialize model by name {name}.")
        
    def add_agents(self, agent_specs: list[AgentSpec]):
        #add agents and start testing 
        for spec in agent_specs:
            self.add_agent(
                spec.name, 
                spec.controller,
                spec.mission
                )

    def reset(self, agent_specs:list[AgentSpec]):
        self.simulator.reset()
        self.clear_agents()
        self.add_agents(agent_specs)


    def clear_agents(self):
        self.simulator.clear_drones()
        self.agents.clear()
