import numpy as np
from project.benchmarking.config import RuntimeConfig
from project.controller.LLM.controller_manager import ControllerManager
from project.controller.LQR.lqr import Controller as LQR
import project.coordinator.coordinator as crd
from project.missions.waypoint.missions import translation_test_mission,translation_mission_random

np.set_printoptions(suppress=True)

videos = [
    {
        "view_name": "back",
        "file_name": "run.mp4"
    }
]

test_controller = LQR()
runtime_config = RuntimeConfig.from_root_seed(1234)
controller_manager = ControllerManager("llm", runtime_config=runtime_config)
coordinator = crd.Coordinator(simulator_seed=runtime_config.seeds.simulator_seed)
coordinator.add_agent(
    name=controller_manager.name,
    controller=controller_manager.controller,
    mission=translation_mission_random(rng=runtime_config.make_mission_rng())
    )

results = coordinator.run(
                max_time=30,
                videos=videos
                )
