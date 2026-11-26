import time

import numpy as np
from agx_bus import AgilexBus, AgilexGripper

from .base import Robot


class Piper(Robot):
    def __init__(self, can, name, *, hz: int = 100, kp: float = 20.0, kd: float = 0.8):
        self.bus = AgilexBus(can, name=name, version="v189")
        self.ee = AgilexGripper(self.bus)

        self.bus.connect()
        self.bus.enable_torque()

        self.kp = kp
        self.kd = kd

        self.hz = hz

        self.qpos = None

    def move_to_home(self):
        state = self.read_states()
        self.qpos = state["qpos"]

        self.move_joints([0.0] * 7, 1.0)

    def move_joints(self, target_qpos, duration):
        started = time.monotonic()

        steps = max(1, round(duration * self.hz))
        dt = duration / steps

        target_qpos = np.asarray(target_qpos)

        for step in range(1, steps + 1):
            t = step / steps
            s = t * t * (3.0 - 2.0 * t)

            action = self.qpos + s * (target_qpos - self.qpos)

            self.bus.move_mit(action[:6], kp=self.kp, kd=self.kd)
            self.ee.move_gripper(width=action[6] * 0.1, force=1.0)

            remaining = started + step * dt - time.monotonic()
            if remaining > 0 and step < steps:
                time.sleep(remaining)
            else:
                started -= remaining

        self.qpos = target_qpos

    def read_states(self):
        joints = self.bus.read_joints()
        gripper = self.ee.read_gripper()

        qpos = np.append(joints.position, gripper.width)
        qvel = np.append(joints.velocity, gripper.force)

        return {"qpos": qpos, "qvel": qvel}

    def move_smoothly(self, qpos, qvel):
        self.bus.move_mit(qpos, qvel, kp=self.kp, kd=self.kd)
