from collections import deque
from threading import Event, Lock, Thread
from time import monotonic

from .robots import Robot
from .robots.cameras import CameraThread, open_camera


class Follower(Thread):
    def __init__(self, robot: Robot, hz):
        super().__init__()

        self.robot = robot
        self.latest_obs = None

        self.cameras = {}
        self.stop_event = Event()
        self.resume_event = Event()

        self.interval = 1 / hz
        self.missed = 0

        self.lock = Lock()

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
        if not self.resume_event.is_set():
            self.previous_call = monotonic() - self.interval
            self.resume_event.set()

        self.q.append((qpos, dt))

    def pause(self):
        self.resume_event.clear()

        with self.lock:
            if len(self.q) > 0:
                self.q.clear()

            self.qpos = None

        self.reset()

    def start_thread(self):
        self.daemon = True

        for cam in self.cameras.values():
            cam.start_thread()

        self.start()

    def stop_thread(self):
        self.stop_event.set()

        for cam in self.cameras.values():
            cam.stop_thread()

    def update_hz(self, hz):
        self.interval = 1 / hz

    def add_camera(self, name, index):
        cap = open_camera(index)
        cam = CameraThread(cap)

        self.cameras[name] = cam

    def get_images(self):
        images = {}
        for name, cam in self.cameras.items():
            images[name] = cam.latest_frame

        return images

    def get_obs(self):
        images = self.get_images()

        obs = {}

        if len(images) > 0:
            obs["images"] = images

        states = self.robot.read_states()
        obs.update(states)

        return obs

    def step(self, qpos, dt):
        obs = self.get_obs()

        self.robot.move_joints(qpos, dt)

        info = {"dt": dt}
        return obs, info

    def reset(self):
        self.robot.move_to_home()
