"""What the expert needs to know about the scene, behind one interface (task 11).

`PrivilegedScene` reads the engine's true state. A perception-driven scene (task 09's
SceneEstimate) implements the same methods, so `Expert(env, scene=...)` runs unchanged on
estimated poses inside the judged policy.

Every pose is in the engine's world frame (table top at z = 0), positions in metres,
rotations as 3x3 matrices whose column 0 is the part's body x axis (a bolt's axis, head at +x).
"""

from __future__ import annotations

from typing import Protocol

import numpy as np


class Scene(Protocol):
    goals: tuple  # rc_engine Goal objects: part, seat, on, pose

    def part_names(self) -> list[str]: ...

    def part_spec(self, name: str): ...  # rc_engine Part: shape, across_flats, length, head_height, thickness, ...

    def part_pose(self, name: str) -> tuple[np.ndarray, np.ndarray]: ...

    def bolt_points(self, name: str) -> dict[str, np.ndarray]: ...

    def seat(self, seat_id: str): ...  # rc_engine Seat: kind, xy, top_z, floor_z, yaw, ...

    def seated_pose(self, goal) -> tuple[np.ndarray, np.ndarray]: ...  # position, wxyz quaternion


class PrivilegedScene:
    """The engine's ground truth, for demos and for testing the expert."""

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
        """Table xy of every movable part, the task's and the clutter, to keep clear of."""
        d = self.env.data
        return [d.xpos[b][:2].copy() for b in self.env.part_body.values()]


def bolt_points_from_pose(part, pos: np.ndarray, rot: np.ndarray) -> dict[str, np.ndarray]:
    """Bolt head, bearing face, tip and axis from a body pose: for estimated scenes."""
    axis = rot[:, 0]
    return {"head": pos + axis * part.head_local_x, "under_head": pos + axis * part.under_head_x,
            "tip": pos + axis * part.tip_x, "axis": axis, "centre": pos}
