"""Geometry shared by the parts: frames, and the height scan that walking policies see."""

from __future__ import annotations

import numpy as np

from romulus.interfaces import Pose3D


def rotation(pose: Pose3D) -> np.ndarray:
    """From the base's frame to the map's: yaw, then pitch, then roll, as in Pose3D."""
    cr, sr = np.cos(pose.roll), np.sin(pose.roll)
    cp, sp = np.cos(pose.pitch), np.sin(pose.pitch)
    cy, sy = np.cos(pose.yaw), np.sin(pose.yaw)
    yaw = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    pitch = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    roll = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    return yaw @ pitch @ roll


def base_to_map(pose: Pose3D, points: np.ndarray) -> np.ndarray:
    """Move Nx3 points from the base's frame at `pose` into the map frame."""
    return points @ rotation(pose).T + np.array([pose.x, pose.y, pose.z])


# The height scan of our walking policies (learning/locomotion/tasks.py): a grid of 17 x 11 points,
# 10 cm apart, centred on the base and turned with its heading, but not its pitch or roll.
SCAN_LENGTH_M = 1.6
SCAN_WIDTH_M = 1.0
SCAN_RESOLUTION_M = 0.1
SCAN_COLS = round(SCAN_LENGTH_M / SCAN_RESOLUTION_M) + 1
SCAN_ROWS = round(SCAN_WIDTH_M / SCAN_RESOLUTION_M) + 1
# Each point is the base's height above the ground there. In simulation, its ray starts this far
# above the base: started at the base, a ray whose ground is above it (uphill on a slope over about
# 22°, or on stairs) starts inside the terrain and reads a drop that isn't there. That made v6 fall
# on steep descents and stop on steep climbs (docs/devlog.md, 2026-11-22).
SCAN_RAY_START_ABOVE_BASE_M = 2.0
# Ground above the base reads negative, down to this, as on the robot: its elevation map ignores
# points more than ElevationSettings.max_above_base_m above the base.
SCAN_MIN_HEIGHT_M = -0.2


def scan_offsets() -> np.ndarray:
    """(SCAN_ROWS * SCAN_COLS) x 2 points in the base's heading frame, row by row along y, as mjlab
    orders them."""
    x = (np.arange(SCAN_COLS) - (SCAN_COLS - 1) / 2) * SCAN_RESOLUTION_M
    y = (np.arange(SCAN_ROWS) - (SCAN_ROWS - 1) / 2) * SCAN_RESOLUTION_M
    grid_x, grid_y = np.meshgrid(x, y, indexing="xy")
    return np.column_stack([grid_x.ravel(), grid_y.ravel()])


def scan_points(pose: Pose3D) -> np.ndarray:
    """The scan's points in the map frame, as N x 2."""
    c, s = np.cos(pose.yaw), np.sin(pose.yaw)
    offsets = scan_offsets()
    return np.column_stack(
        [
            pose.x + c * offsets[:, 0] - s * offsets[:, 1],
            pose.y + s * offsets[:, 0] + c * offsets[:, 1],
        ]
    )


def pose_from_quaternion(position: np.ndarray, quaternion: np.ndarray) -> Pose3D:
    """A pose from a position and a w, x, y, z orientation, as MuJoCo and the IMU give them."""
    w, x, y, z = quaternion
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1.0, 1.0))
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return Pose3D(*(float(v) for v in position), float(roll), float(pitch), float(yaw))
