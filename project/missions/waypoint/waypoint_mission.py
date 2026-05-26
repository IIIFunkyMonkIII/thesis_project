import numpy as np
from dataclasses import dataclass
from collections import deque
from enum import Enum, auto
from project.missions.base_class import Mission, MissionTarget

class WaypointMission(Mission):
    def __init__(self, waypoints:deque[MissionTarget], score=10):
        super().__init__(score)
        self.waypoints = waypoints
        self.num_waypoints = len(waypoints)
        self.cleared_waypoints = 0
        self.previous_waypoint = MissionTarget(
            np.array([0, 0, 0]),
            np.array([0, 0, 1])
        )

        self.positional_precission = 0.5
        self.directional_precission = 0.95
        self.min_speed = 0.001
        self.waypoint_score = self.max_score / len(self.waypoints)

    def get_target(self) -> MissionTarget|None:
        if len(self.waypoints) != 0:
            return self.waypoints[0]
        return None
    
    def should_advance(self, pos:np.ndarray, vel:np.ndarray) -> bool:
        waypoint = self.get_target()
    
        if  waypoint is None:
            return False

        if np.linalg.norm(waypoint.pos-pos) >= self.positional_precission:
            return False
        
        speed = np.linalg.norm(vel)

        if waypoint.dir is not None:
            speed = np.linalg.norm(vel)

            if speed >= self.min_speed:
                vel_dir = vel / speed
                if (waypoint.dir @ vel_dir) <= self.directional_precission:
                    return False
        
        return True
    
    def _update_score(self, pos):
        if len(self.waypoints) <= 0:
            self.score = self.max_score
            return

        current = self.waypoints[0].pos
        previous_pos = self.previous_waypoint.pos

        segment = current - previous_pos
        total_distance = float(np.linalg.norm(segment))

        if total_distance <= 1e-8:
            partial_score = 0.0
        else:
            segment_dir = segment / total_distance
            remaining_distance = float(max(0.0, np.dot(segment_dir, current - pos)))
            progress = float(np.clip(1 - remaining_distance / total_distance, 0.0, 1.0))
            partial_score = self.waypoint_score * progress

        self.score = self.cleared_waypoints * self.waypoint_score + partial_score

    def evaluate_progress(self, pos, vel, **kwargs):
        if self.should_advance(pos, vel):
            #Advance waypoint and keep previous for progress measurements
            self.previous_waypoint = self.waypoints.popleft()
            self.cleared_waypoints += 1

        self._update_score(pos)

    def get_score(self) -> float:
        return self.score
        

