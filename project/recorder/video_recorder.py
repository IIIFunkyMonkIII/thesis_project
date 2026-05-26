import importlib
from abc import ABC, abstractmethod
from pathlib import Path

class Recorder:
    @abstractmethod
    def record_start_frame(self) -> None:
        pass

    @abstractmethod
    def close_recording(self) -> None:
        pass

    @abstractmethod
    def capture_frame(self, time_step:int, max_time_steps:int|None) -> None:
        pass


class NullRecorder(Recorder):
    def record_start_frame(self) -> None:
        pass

    def close_recording(self) -> None:
        pass

    def capture_frame(self, time_step:int, max_time_steps:int|None) -> None:
        pass

class VideoRecorder(Recorder):
    SNAPSHOT_TIMEOUT_SECONDS = 5.0

    def __init__(self, sim, videos, dt):
        self.videos = [dict(video) for video in videos]
        self.sim = sim
        self.dt = float(dt)
        self.sim_fps = max(1, int(round(1 / self.dt)))

        for video in self.videos:
            fps = int(video.get("fps", self.sim_fps))
            fps = max(1, min(self.sim_fps, fps))
            video["fps"] = fps
            video["capture_period"] = 1.0 / fps
            video["next_capture_time"] = video["capture_period"]
            video["snapshot_timeout_seconds"] = float(
                video.get("snapshot_timeout_seconds", self.SNAPSHOT_TIMEOUT_SECONDS),
            )

    def record_start_frame(self) -> None:
        # Import imageio
        imageio = importlib.import_module('imageio')

        # Open each video
        for video in self.videos:
            file_name = Path(video["file_name"])
            file_name.parent.mkdir(parents=True, exist_ok=True)
            print(
                f"Creating a video from view {video['view_name']} "
                f"with name {file_name} and fps {video['fps']}",
            )
            
            # Create video writer
            video["writer"] = imageio.get_writer(
                str(file_name),
                format="FFMPEG",
                mode="I",
                fps=video["fps"],
            )

            # Add first frame of simulation
            rgba = self.sim.snapshot(
                video["view_name"],
                timeout_seconds=video["snapshot_timeout_seconds"],
            )
            video["writer"].append_data(rgba)
    
    def close_recording(self) -> None:
        for video in self.videos:
            # Close video
            video["writer"].close()

    def capture_frame(self, time_step:int, max_time_steps:int|None) -> None:
        if (time_step % self.sim_fps == 0) and max_time_steps is not None:
            print(f' {time_step} / {max_time_steps}')

        current_time = time_step * self.dt
        for video in self.videos:
            if current_time + 1e-9 < video["next_capture_time"]:
                continue

            # Add frame to video
            rgba = self.sim.snapshot(
                video["view_name"],
                timeout_seconds=video["snapshot_timeout_seconds"],
            )
            video["writer"].append_data(rgba)
            while video["next_capture_time"] <= current_time + 1e-9:
                video["next_capture_time"] += video["capture_period"]
