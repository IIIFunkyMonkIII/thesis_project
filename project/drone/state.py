from enum import Enum, auto

class DroneState(Enum):
    #Drone Failures
    INACTIVE = auto()
    CRASHED = auto()
    GROUNDED = auto()
    FLIPPED = auto()
    OUT_OF_BOUNDS = auto()

    #Controller Failures
    INVALID_OUTPUT = auto()
    DISREGARDED_MISSION = auto()
    
    #Time Based Failures
    TIMEOUT = auto()

    #Active
    ACTIVE = auto()

    #Success
    SUCCESS = auto()
