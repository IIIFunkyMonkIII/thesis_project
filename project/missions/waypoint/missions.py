import numpy as np
from collections import deque
from project.missions.waypoint.waypoint_mission import MissionTarget
from project.missions.waypoint.waypoint_mission import WaypointMission

def translation_test_mission(
    origin=np.array([0.0, 0.0, 1.0]),
    side_length=2.0,
):
    o = np.asarray(origin, dtype=float)

    p0 = o
    p1 = o + np.array([side_length, 0.0, 0.0])
    p2 = o + np.array([side_length, side_length, 0.0])
    p3 = o + np.array([0.0, side_length, 0.0])
    p4 = o  # return to start

    d0 = np.array([0,0,1.0])
    d1 = np.array([1.0,0,0])
    d2 = np.array([0,1.0,0])
    d3 = np.array([-1.0,0,0])
    d4 = np.array([0.0,-1.0,0])

    points = [p0, p1, p2, p3, p4]
    directions = [d0,d1,d2,d3,d4]

    waypoints = deque()

    for p, d in zip(points,directions):
        # Direction irrelevant for translation test
        waypoints.append(
            MissionTarget(
                pos=p,
                dir=d  # dummy direction
            )
        )

    return WaypointMission(waypoints)

def sample_integer_excluding(
    rng: np.random.Generator,
    start: int,
    stop: int,
    exclude: float,
) -> int:
    candidates = [value for value in range(start, stop) if value != int(exclude)]
    if not candidates:
        raise ValueError("No candidates remain after applying the exclusion.")

    return int(rng.choice(candidates))

def translation_mission_random(
    origin=np.array([0, 0, 1]),
    side_length=4,
    num_waypoints:int=2,
    rng: np.random.Generator | None = None,
):
    if rng is None:
        rng = np.random.default_rng()

    o = np.asarray(origin, dtype=float)

    points = [o]
    for _ in range(0,num_waypoints):
        point = np.zeros(3)
        for i, coord in enumerate(points[-1]):
            point[i] = sample_integer_excluding(rng, 1, side_length, coord)
        points.append(point)
    points.append(o)

    directions = [np.array([0.0,0.0,1.0])]
    for a,b in zip(points, points[1:]):
        dir = b-a
        n = np.linalg.norm(dir)
        directions.append(dir/n)
    waypoints = deque()

    for p, d in zip(points,directions):
        waypoints.append(
            MissionTarget(
                pos=p,
                dir=d
            )
        )

    return WaypointMission(waypoints)

    
