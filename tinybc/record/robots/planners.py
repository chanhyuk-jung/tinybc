import numpy as np
import placo
from numpy.typing import ArrayLike


class LinearTaskPlanner:
    def __init__(self, count, alpha: float = 1.0):
        self.count = max(count, 2)
        self.alpha = alpha

        self.start = np.eye(4)

    def set_start(self, frame: ArrayLike):
        self.start = np.asarray(frame, dtype=np.float64)

    def plan(self, end):
        for i in range(self.count):
            frame = placo.interpolate_frames(self.start, end, (i + 1) / self.count)
            yield frame

        self.start = end


class JointPlanner:
    def __init__(self, dt, alpha: float = 1.0, max_vel: float = 100.0):
        self.dt = dt
        self.alpha = alpha

        self.start = np.zeros(7)
        self.max_vel = max_vel

    def set_start(self, qpos: ArrayLike):
        self.start = np.asarray(qpos, dtype=np.float64)

    def plan(self, end, dt):
        vel = (end - self.start) / dt
        end = end * self.alpha + self.start * (1 - self.alpha)

        max_vel = np.ones_like(vel) * self.max_vel
        vel = np.min(np.stack([vel, max_vel]), axis=0)

        times = np.linspace(0, 1, max(int(dt / self.dt), 2))
        times = times[1:] * dt

        for t in times:
            waypoint = self.start + vel * t

            yield waypoint

        self.start = end
