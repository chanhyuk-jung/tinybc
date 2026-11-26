from abc import ABC, abstractmethod
from collections import deque
from threading import Event, Lock, Thread
from time import monotonic

from .robots import Robot
from .robots.cameras import CameraThread, open_camera


class Follower(ABC, Thread):
    def __init__(self, interval):
        super().__init__()

        self.stop_event = Event()
        self.interval = interval
        self.missed = 0

        self.lock = Lock()

        self.resume_event = Event()

        self.q = deque(maxlen=1)
        self.previous_call = monotonic()

        self.qpos = None

    def run(self):
        while not self.stop_event.is_set():
            self.resume_event.wait()

            t = monotonic()
            intervals_since_last_call = (t - self.previous_call) / self.interval

            if intervals_since_last_call >= 1:
                self.previous_call += self.interval * int(intervals_since_last_call)

                missed = int(intervals_since_last_call) - 1
                self.missed += missed

                if missed > 0:
                    print(
                        f"warning: missed {missed} runs at {t}, missed total: {self.missed}"
                    )

                with self.lock:
                    if len(self.q) > 0:
                        self.qpos, delta = self.q.popleft()

                    if self.qpos is not None:
                        self.latest_obs, _ = self.step(self.qpos, dt=delta)

            next_call_time = self.previous_call + self.interval - monotonic()
            if next_call_time > 0:
                self.stop_event.wait(next_call_time)

    def append(self, qpos, dt):
        with self.lock:
            self.q.append((qpos, dt))

    def resume(self):
        self.previous_call = monotonic()
        self.resume_event.set()

    def pause(self):
        with self.lock:
            self.q.clear()
            self.qpos = None

        self.resume_event.clear()

    def stop(self):
        self.stop_event.set()

    def start_thread(self):
        self.daemon = True
        self.start()

    def stop_thread(self):
        self.stop()

    def update_interval(self, interval):
        self.interval = interval

    @abstractmethod
    def step(self, qpos, dt: float) -> dict:
        pass

    @abstractmethod
    def reset(self) -> dict:
        pass


class SingleFollower(Follower):
    def __init__(
        self,
        robot: Robot,
        wrist,
        top,
        hz: int = 30,
    ):
        super().__init__(1 / hz)

        self.robot = robot

        wrist_cap = open_camera(wrist)
        self.wrist_cam = CameraThread(wrist_cap)

        top_cap = open_camera(top)
        self.top_cam = CameraThread(top_cap)

        self.latest_obs = None

    def start_thread(self):
        self.wrist_cam.start_thread()
        self.top_cam.start_thread()

        self.daemon = True
        self.start()

    def stop_thread(self):
        self.pause()

        self.wrist_cam.stop_thread()
        self.top_cam.stop_thread()

        self.robot.move_to_home()

    def get_obs(self):
        images = {
            "top": self.top_cam.async_read(),
            "wrist": self.wrist_cam.async_read(),
        }

        states = self.robot.read_states()

        obs = {"images": images, "qpos": states["qpos"], "qvel": states["qvel"]}
        return obs

    def step(self, qpos, dt):
        obs = self.get_obs()

        self.robot.move_joints(qpos, dt)
        self.prev_qpos = qpos

        info = {"dt": dt}
        return obs, info

    def reset(self):
        self.pause()

        return self.get_obs(), {}


class BimanualFollower(Follower):
    def __init__(
        self,
        hz: int,
        robot: Robot,
        left,
        right,
        top,
        fps: int = 30,
    ):
        super().__init__(1 / hz)

        self.robot = robot

        left_cap = open_camera(left, fps=fps)
        self.left_cam = CameraThread(left_cap)

        right_cap = open_camera(right, fps=fps)
        self.right_cam = CameraThread(right_cap)

        top_cap = open_camera(top, fps=fps)
        self.top_cam = CameraThread(top_cap)

        self.latest_obs = None

    def start_thread(self):
        self.left_cam.start_thread()
        self.right_cam.start_thread()

        self.top_cam.start_thread()

        self.daemon = True
        self.start()

    def stop_thread(self):
        self.pause()

        self.left_cam.stop_thread()
        self.right_cam.stop_thread()

        self.top_cam.stop_thread()

        self.robot.move_to_home()

    def get_obs(self):
        images = {
            "left": self.left_cam.async_read(),
            "right": self.right_cam.async_read(),
            "top": self.top_cam.async_read(),
        }

        states = self.robot.read_states()

        obs = {"images": images, "qpos": states["qpos"], "qvel": states["qvel"]}
        return obs

    def step(self, qpos, dt):
        obs = self.get_obs()

        self.robot.move_joints(qpos, dt)
        self.prev_qpos = qpos

        info = {"dt": dt}
        return obs, info

    def reset(self):
        self.pause()

        return self.get_obs(), {}
