from abc import ABC, abstractmethod

import numpy as np
import placo
from numpy.typing import ArrayLike, NDArray


class Solver(ABC):
    @abstractmethod
    def set_qpos(self, qpos: ArrayLike):
        pass

    @abstractmethod
    def get_qpos(self):
        pass

    @abstractmethod
    def forward(self):
        pass

    @abstractmethod
    def inverse(
        self, frame: ArrayLike, *, vel: ArrayLike | None = None, dt: float
    ) -> list[float]:
        pass


class DynamicsSolver(Solver):
    robot: placo.RobotWrapper
    solver: placo.DynamicsSolver

    effector_task: placo.DynamicsFrameTask

    def __init__(
        self,
        urdf: str,
        *,
        effector_name: str,
        pos_weight: float = 1.0,
        rot_weight: float = 0.1,
        iters: int = 4,
        dof: int = 6,
    ) -> None:
        self.effector_name = effector_name

        self.robot = robot = placo.RobotWrapper(urdf)
        self.solver = solver = placo.DynamicsSolver(robot)

        self.joint_names = list(self.robot.joint_names())

        solver.enable_joint_limits(True)
        solver.enable_velocity_limits(True)

        solver.mask_fbase(True)

        self.effector_task = effector_task = solver.add_frame_task(
            effector_name, np.eye(4)
        )
        effector_task.configure(effector_name, "soft", pos_weight, rot_weight)

        effector_task.T_world_frame = solver.robot.get_T_world_frame(effector_name)

        posture = solver.add_joints_task()
        posture.set_joints(dict.fromkeys(self.joint_names, 0.0))
        posture.configure("posture", "soft", 1e-3)

        self.iters = iters
        self.dof = dof

    def set_qpos(self, qpos: ArrayLike) -> None:
        qpos = np.asarray(qpos, dtype=np.float64)

        for name, joint in zip(
            self.joint_names[: self.dof], qpos[: self.dof], strict=True
        ):
            self.robot.set_joint(name, float(joint))

        self.robot.update_kinematics()

    def set_qvel(self, qvel: ArrayLike) -> None:
        qvel = np.asarray(qvel, dtype=np.float64)

        for name, joint in zip(
            self.joint_names[: self.dof], qvel[: self.dof], strict=True
        ):
            self.robot.set_joint_velocity(name, float(joint))

        self.robot.update_kinematics()

    def get_qpos(self) -> list[float]:
        return [self.robot.get_joint(name) for name in self.joint_names[: self.dof]]

    def get_qvel(self) -> list[float]:
        return [
            self.robot.get_joint_velocity(name) for name in self.joint_names[: self.dof]
        ]

    def forward(self) -> NDArray[np.float64]:
        frame = self.robot.get_T_world_frame(self.effector_name)
        return frame

    def inverse(
        self,
        frame: ArrayLike,
        *,
        vel: ArrayLike | None = None,
        dt: float,
    ) -> list[float]:
        self.effector_task.T_world_frame = np.asarray(frame)

        if vel is not None:
            self.effector_task.position().dtarget_world = np.asarray(vel)

        self.solver.dt = dt / self.iters

        for _ in range(self.iters):
            self.solver.solve(True)
            self.robot.update_kinematics()

        qpos = self.get_qpos()
        return qpos
