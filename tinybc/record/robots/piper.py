import time

import numpy as np
from agx_bus import AgilexBus, AgilexGripper

from .base import Robot


class Piper(Robot):
    def __init__(
        self,
        can,
        name,
        version: str = "default",
        *,
        hz: int = 100,
        kp: float = 20.0,
        kd: float = 0.8,
    ):
        self.bus = AgilexBus(can, name=name, version=version)
        self.ee = AgilexGripper(self.bus)

        self.bus.connect()
        self.bus.enable_torque()

        self.kp = kp
        self.kd = kd

        self.hz = hz

        state = self.read_states()
        self.qpos = state["qpos"]

    def read_states(self):
        joints = self.bus.read_joints()
        gripper = self.ee.read_gripper()

        qpos = np.append(joints.position, gripper.width)
        qvel = np.append(joints.velocity, gripper.force)

        return {"qpos": qpos, "qvel": qvel}

    def move_joints(self, qpos, duration):
        started = time.monotonic()

        steps = max(1, round(duration * self.hz))
        dt = duration / steps

        for step in range(1, steps + 1):
            t = step / steps
            s = t * t * (3.0 - 2.0 * t)

            action = self.qpos + s * (qpos - self.qpos)

            self.bus.move_mit(action[:6], kp=self.kp, kd=self.kd)
            self.ee.move_gripper(width=action[6] * 0.1, force=1.0)

            remaining = started + step * dt - time.monotonic()
            if remaining > 0 and step < steps:
                time.sleep(remaining)
            else:
                started -= remaining

        self.qpos = qpos

    def move_to_home(self):
        self.move_joints(np.array([0.0] * 7), 1.0)


class BimanualPiper(Robot):
    def __init__(
        self,
        left,
        right,
        name,
        version: str = "default",
        *,
        hz: int = 100,
        kp: float = 20.0,
        kd: float = 0.8,
    ):
        self.left_bus = AgilexBus(left, name=name, version=version)
        self.left_ee = AgilexGripper(self.left_bus)

        self.left_bus.connect()
        self.left_bus.enable_torque()

        self.right_bus = AgilexBus(right, name=name, version=version)
        self.right_ee = AgilexGripper(self.right_bus)

        self.right_bus.connect()
        self.right_bus.enable_torque()

        self.kp = kp
        self.kd = kd

        self.hz = hz

        state = self.read_states()
        self.qpos = state["qpos"]

    def read_states(self):
        joints = self.left_bus.read_joints()
        gripper = self.left_ee.read_gripper()

        left_qpos = np.append(joints.position, gripper.width)
        left_qvel = np.append(joints.velocity, gripper.force)

        joints = self.right_bus.read_joints()
        gripper = self.right_ee.read_gripper()

        right_qpos = np.append(joints.position, gripper.width)
        right_qvel = np.append(joints.velocity, gripper.force)

        return {
            "qpos": np.append(left_qpos, right_qpos),
            "qvel": np.append(left_qvel, right_qvel),
        }

    def move_joints(self, qpos, duration):
        started = time.monotonic()

        steps = max(1, round(duration * self.hz))
        dt = duration / steps

        for step in range(1, steps + 1):
            t = step / steps
            s = t * t * (3.0 - 2.0 * t)

            action = self.qpos + s * (qpos - self.qpos)

            self.left_bus.move_mit(action[:6], kp=self.kp, kd=self.kd)
            self.left_ee.move_gripper(width=action[6] * 0.1, force=1.0)

            action = action[7:]

            self.right_bus.move_mit(action[:6], kp=self.kp, kd=self.kd)
            self.right_ee.move_gripper(width=action[6] * 0.1, force=1.0)

            remaining = started + step * dt - time.monotonic()
            if remaining > 0 and step < steps:
                time.sleep(remaining)
            else:
                started -= remaining

        self.qpos = qpos

    def move_to_home(self):
        self.move_joints(np.array([0.0] * 14), 1.0)
