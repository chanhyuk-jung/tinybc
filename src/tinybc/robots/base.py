from abc import ABC, abstractmethod


class Robot(ABC):
    @abstractmethod
    def move_to_home(self):
        pass

    @abstractmethod
    def move_joints(self, qpos, duration):
        pass

    @abstractmethod
    def read_states(self):
        pass
