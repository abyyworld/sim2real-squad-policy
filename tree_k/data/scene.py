from __future__ import annotations
from typing import Protocol
import numpy as np

class Scene(Protocol):
    goals: tuple

    def part_names(self) -> list[str]:
        ...

    def part_spec(self, name: str):
        ...

    def part_pose(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        ...

    def bolt_points(self, name: str) -> dict[str, np.ndarray]:
        ...

    def seat(self, seat_id: str):
        ...

    def seated_pose(self, goal) -> tuple[np.ndarray, np.ndarray]:
        ...

class PrivilegedScene:

    def __init__(self, env) -> None:
        self.env = env

    @property
    def goals(self) -> tuple:
        return self.env.task.goals

    def part_names(self) -> list[str]:
        return [tp.name for tp in self.env.task.parts]

    def part_spec(self, name: str):
        return self.env.task.part(name).part

    def part_pose(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        return self.env.part_pose(name)

    def bolt_points(self, name: str) -> dict[str, np.ndarray]:
        return self.env.bolt_points(name)

    def seat(self, seat_id: str):
        return self.env.seats[seat_id]

    def seated_pose(self, goal) -> tuple[np.ndarray, np.ndarray]:
        return self.env.seated_pose(goal)

    def obstacle_xy(self) -> list[np.ndarray]:
        d = self.env.data
        return [d.xpos[b][:2].copy() for b in self.env.part_body.values()]

def bolt_points_from_pose(part, pos: np.ndarray, rot: np.ndarray) -> dict[str, np.ndarray]:
    axis = rot[:, 0]
    return {'head': pos + axis * part.head_local_x, 'under_head': pos + axis * part.under_head_x, 'tip': pos + axis * part.tip_x, 'axis': axis, 'centre': pos}
