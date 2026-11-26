from abc import ABC, abstractmethod


class Robot(ABC):
    @abstractmethod
    def move_to_home(self):
        pass

    @abstractmethod
    def move_joints(self, target_qpos, duration):
        pass

    @abstractmethod
    def read_states(self):
        pass
