from ollama import chat
from ollama import ChatResponse
from dataclasses import dataclass
from collections import deque
from pathlib import Path
import numpy as np
import time

import json
from statistics import mean
from collections import Counter
import requests

from project.benchmarking.config import (
    LLMGenerationConfig,
    default_prompt_designer_llm_config,
)
from project.drone.state import DroneState
from project.coordinator.agent_result import AgentResult


class PromptID:
    def __init__(self, path="prompt_id.txt"):
        self.path = Path(path)

    def next(self) -> int:
        if self.path.exists():
            value = int(self.path.read_text())
        else:
            value = 0

        value += 1
        self.path.write_text(str(value))
        return value

def vec_norm(x, y, z):
    return np.linalg.norm(
        np.stack([x, y, z], axis=0),
        axis=0
    )

class Prompt:
    def __init__(self, prompt:str, ID:int|None = None) -> None:
        self.id: int = ID or PromptID().next()
        self.results:list[AgentResult] = []
        self.mean_score:float = 0.0
        self.prompt:str = prompt

    @property
    def is_tested(self) -> bool:
        return len(self.results) > 0


    def add_result(self, result:AgentResult):
        self.results.append(result)
        self.mean_score = mean(result.score for result in self.results)

    def _sample_trajectory(self, t, sim_log, speed, torque, n=3):
        if len(t) == 0:
            return []

        indices = np.linspace(0, len(t) - 1, n, dtype=int)

        samples = []
        for i in indices:
            samples.append({
                "t": float(t[i]),
                "z": float(sim_log.p_z[i]),
                "speed": float(speed[i]),
                "torque": float(torque[i]),
                "thrust": float(sim_log.f_z[i]),
            })

        return samples

    def to_string(self) -> str: 
        if len(self.results) > 0:
            trials = []
            for i, result in enumerate(self.results):
                t = result.log.time
                
                ctrl_log = result.log.controller_log
                sim_log = result.log.sim_log
                mission_log = result.log.mission_log

                speed = vec_norm(sim_log.v_x, sim_log.v_y, sim_log.v_z)
                torque = vec_norm(sim_log.tau_x, sim_log.tau_y, sim_log.tau_z)

                active_tol = 0.01
                active_steps = sum(
                    (np.asarray(ctrl_log.f_z_cmd) >= active_tol) |
                    (vec_norm(ctrl_log.tau_x_cmd, ctrl_log.tau_y_cmd, ctrl_log.f_z_cmd) >= active_tol)
                )
                active_command_fraction = active_steps/len(ctrl_log.f_z_cmd)


                final_distance_to_waypoint = np.linalg.norm([
                                                             mission_log.p_x[-1]-sim_log.p_x[-1],
                                                             mission_log.p_y[-1]-sim_log.p_y[-1],
                                                             mission_log.p_z[-1]-sim_log.p_z[-1]
                                                            ])

                trials.append({
                    "trial_index": i,
                    "score": result.score,
                    "final_drone_state": str(result.state),
                    "metrics":{
                        "episode_duration": t[-1],
                        "max_altitude": max(sim_log.p_z),
                        "final_altitude": sim_log.p_z[-1],
                        "mean_altitude": mean(sim_log.p_z),
                        "max_speed": max(speed),
                        "average_speed": mean(speed),
                        "final_distance_to_waypoint": final_distance_to_waypoint,
                        "max_thrust_command": max(ctrl_log.f_z_cmd),
                        "mean_thrust_command": mean(ctrl_log.f_z_cmd),
                        "max_thrust": max(sim_log.f_z),
                        "mean_thrust": mean(sim_log.f_z),
                        "max_torque_norm": max(torque),
                        "mean_torque_norm": mean(torque),
                        "active_command_fraction": active_command_fraction,
                    },
                    "samples":self._sample_trajectory(
                        t=t,
                        sim_log=sim_log,
                        speed=speed,
                        torque=torque,
                        n=3
                    )
                })

            summary = {
                "total_trials": len(self.results),
                "mean_score": self.mean_score
            }

            record = {
                "prompt_id":self.id,
                "prompt_text": self.prompt,
                "test_results": trials,
                "summary": summary
            }

            return (
                "PROMPT_RECORD_START\n"
                + json.dumps(record, indent=2)
                + "\nPROMPT_RECORD_END\n"
            )
        
        return ""
    
    def to_dict(self):
        return {
            "prompt_id":self.id,
            "prompt": self.prompt,
            "mean_score": self.mean_score,
            "results": [
                {
                    "score": r.score,
                    "state": str(r.state),
                }
                for r in self.results
            ]
        }

#Make a prompt archive and successively remove underperformers?
class PromptBuffer:
    def __init__(self, buffer_size:int=5):
        self.max_size = buffer_size
        self.buffer:list[Prompt] = []

    def add(self, prompt: Prompt):
        for i, existing in enumerate(self.buffer):
            if existing.id == prompt.id:
                self.buffer[i] = prompt
                self.buffer.sort(key=lambda x: x.mean_score, reverse=True)
                return

        if len(self.buffer) < self.max_size:
            self.buffer.append(prompt)
            self.buffer.sort(key=lambda x: x.mean_score, reverse=True)
            return

        if prompt.mean_score <= self.buffer[-1].mean_score:
            return  # discard

        self.buffer[-1] = prompt
        self.buffer.sort(key=lambda x: x.mean_score, reverse=True)

    def clear(self):
        self.buffer.clear()
    
    def get_frames(self):
        return list(self.buffer)
    
    def get_best_prompt(self) -> Prompt|None:
        if len(self.buffer):
            return self.buffer[0]
        return 

    def show(self):
        for prompt in self.buffer:
            print(prompt.to_string())
    
    def save(self, path: str | Path):
        data = [prompt.to_dict() for prompt in self.buffer]

        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    def load(self, path: str | Path):
            path = Path(path)

            if not path.exists():
                return

            with open(path, "r") as f:
                data = json.load(f)

            self.buffer.clear()

            for item in data:
                prompt = Prompt(
                    item["prompt"],
                    item.get("prompt_id", PromptID().next())
                    )
                prompt.mean_score = item.get("mean_score", 0.0)
                self.buffer.append(prompt)

            self.buffer.sort(key=lambda x: x.mean_score, reverse=True)

class PromptDesigner:
    def __init__(self, model_config: LLMGenerationConfig | None = None):
        self.model_config = (
            model_config
            if model_config is not None
            else default_prompt_designer_llm_config()
        )

        prompt_dir = Path(__file__).resolve().parent
        self.SYSTEM_PROMPT = (prompt_dir / "system_prompt.txt").read_text()
        self.USER_PROMPT = (prompt_dir / "user_prompt.txt").read_text()

    def create_user_message(self, buffer: PromptBuffer) -> str:
        frames = buffer.get_frames()

        parts = []

        # Header
        parts.append("=== PROMPT_BUFFER_START ===")

        for i, frame in enumerate(frames):
            parts.append(f"\n--- PROMPT_RECORD_{i} ---")
            parts.append(frame.to_string())

        parts.append("=== PROMPT_BUFFER_END ===")

        # Explicit task separator
        parts.append("\n=== DESIGN_TASK ===")
        parts.append(self.USER_PROMPT)

        return "\n".join(parts)

    def create_new_prompt(self, buffer: PromptBuffer) -> str:
        # response: ChatResponse = chat(
        #     model=self.model, 
        #     messages=[
        #     {
        #         'role': 'system',
        #         'content': self.SYSTEM_PROMPT
        #     },      
        #     {
        #         'role': 'user',
        #         'content': self.create_user_message(buffer)
        #     }],
        #     think=True,
        #     stream=False,
        # )

        
        url = "https://chat.illinois.edu/api/chat-api/chat"
        headers = {
            "Content-Type": "application/json"
        }
        data = {
            "model": self.model_config.model,
            "messages": [
                {
                    "role": "system",
                    "content": self.SYSTEM_PROMPT
                },
                {
                    "role": "user",
                    "content": self.create_user_message(buffer)
                }
            ],
            "api_key": "uc_a11699236cc14728a82104e877f93100",
            "course_name": "drone-controller",
            "stream": False,
            "temperature": self.model_config.temperature,
            "retrieval_only": False
        }

        last_payload = None
        last_error = None
        content = None

        for attempt in range(5):
            try:
                response = requests.post(
                                         url, 
                                         headers=headers, 
                                         json=data,
                                         timeout=(10, 120)
                                         )

                print("status:", response.status_code)
                print("headers:", response.headers.get("content-type"))

                response.raise_for_status()

                payload = response.json()
                last_payload = payload

                content = payload.get("message")
                if content is not None and content.strip() != "":
                    return content

                last_error = f"Empty message in payload: {payload}"

            except (requests.RequestException, ValueError) as e:
                last_error = e

            if attempt < 4:
                time.sleep(1.0)

        assert False, f"Prompt design failed after 5 attempts. Last error: {last_error}, Last payload: {last_payload}"

            
