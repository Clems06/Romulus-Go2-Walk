"""Odometry from the legs and the IMU, for the real robot without Unitree's sport mode.

Our walking policy replaces the onboard controller, and with it rt/sportmodestate's odometry. SLAM
(mapping/slam.py) still needs a starting guess for each scan, and the walker a pose between scans.

- **Orientation** is the IMU's quaternion: roll and pitch from gravity don't drift, yaw slowly does.
- **Velocity** from the feet on the ground, which don't move: the base moves at minus their
  velocity relative to it, from the joints' speeds through the legs' kinematics, and the body's
  rotation. A foot counts as on the ground as the ground pushes it up, a force read from its leg's
  motor torques through the same kinematics: from STANCE_FORCE_N, fully. This needs no contact
  sensor, which the simulator doesn't publish. Without torques, or with no foot loaded, the lowest
  feet count: that alone takes swing feet near the ground for stance, and read 30% short in
  `unitree_mujoco`, against 7% from the torques (docs/devlog.md, 2026-12-02).
- **Position** integrates that velocity, in the odometry frame: the base's pose at the start, with
  the IMU's yaw.

It drifts, as any odometry does, with slipping feet and the IMU's yaw: SLAM corrects it.
"""

from __future__ import annotations

import bisect
import math
import threading
from collections import deque

import numpy as np

from romulus.interfaces import Pose3D

# From unitree_ros go2_description.urdf, legs in the motors' order: FR, FL, RR, RL.
HIP_POSITIONS = np.array(
    [[0.1934, -0.0465, 0.0], [0.1934, 0.0465, 0.0], [-0.1934, -0.0465, 0.0], [-0.1934, 0.0465, 0.0]]
)
HIP_TO_THIGH_Y = np.array([-0.0955, 0.0955, -0.0955, 0.0955])
THIGH_LENGTH_M = 0.213
CALF_LENGTH_M = 0.213
CONTACT_SCALE_M = 0.01
"""Without torques: a foot this much higher than the lowest counts e times less."""
STANCE_FORCE_N = (20.0, 60.0)
"""A foot pushed up by the ground with less than the first doesn't count; from the second, fully.
Standing, each carries about 37 N."""
_DIFFERENCE_STEP = 1e-5
_HISTORY_LENGTH = 400


def foot_positions(q: np.ndarray) -> np.ndarray:
    """The four feet in the base's frame, 4 x 3, from the 12 joint angles in the motors' order."""
    q = np.asarray(q, dtype=np.float64).reshape(4, 3)
    hip, thigh, calf = q[:, 0], q[:, 1], q[:, 2]
    # In the thigh's frame, before the hip's roll: both pitch joints turn about y.
    x = -THIGH_LENGTH_M * np.sin(thigh) - CALF_LENGTH_M * np.sin(thigh + calf)
    z = -THIGH_LENGTH_M * np.cos(thigh) - CALF_LENGTH_M * np.cos(thigh + calf)
    y = HIP_TO_THIGH_Y
    c, s = np.cos(hip), np.sin(hip)
    return HIP_POSITIONS + np.column_stack([x, c * y - s * z, s * y + c * z])


def body_rotation(quaternion: np.ndarray) -> np.ndarray:
    """From the body's frame to the world's, from w, x, y, z."""
    w, x, y, z = np.asarray(quaternion, dtype=np.float64) / np.linalg.norm(quaternion)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def roll_pitch_yaw(quaternion: np.ndarray) -> tuple[float, float, float]:
    w, x, y, z = np.asarray(quaternion, dtype=np.float64) / np.linalg.norm(quaternion)
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


def leg_jacobians(q: np.ndarray) -> np.ndarray:
    """4 x 3 x 3: how each foot moves in the base's frame with each of its leg's three joints."""
    q = np.asarray(q, dtype=np.float64)
    jacobians = np.empty((4, 3, 3))
    for joint in range(3):
        step = np.zeros(12)
        step[joint::3] = _DIFFERENCE_STEP
        jacobians[:, :, joint] = (foot_positions(q + step) - foot_positions(q - step)) / (
            2 * _DIFFERENCE_STEP
        )
    return jacobians


def ground_forces(q: np.ndarray, tau: np.ndarray, quaternion: np.ndarray) -> np.ndarray:
    """4 x 3: the force of the ground on each foot, in the world's axes, from the motors' torques,
    neglecting the legs' own weight and inertia."""
    jacobians = leg_jacobians(q)
    tau = np.asarray(tau, dtype=np.float64).reshape(4, 3)
    forces = np.empty((4, 3))
    for leg in range(4):
        try:
            forces[leg] = -np.linalg.solve(jacobians[leg].T, tau[leg])
        except np.linalg.LinAlgError:  # a leg folded or stretched straight
            forces[leg] = 0.0
    return forces @ body_rotation(quaternion).T


def stance_weights(
    q: np.ndarray, quaternion: np.ndarray, tau: np.ndarray | None = None
) -> np.ndarray:
    """How much each foot counts as on the ground, from 0 to 1."""
    if tau is not None:
        low, high = STANCE_FORCE_N
        weights = np.clip((ground_forces(q, tau, quaternion)[:, 2] - low) / (high - low), 0, 1)
        if weights.sum() >= 0.5:
            return weights
    heights = foot_positions(q) @ body_rotation(quaternion)[2]
    return np.exp(-(heights - heights.min()) / CONTACT_SCALE_M)


def base_velocity(
    q: np.ndarray,
    dq: np.ndarray,
    gyro: np.ndarray,
    quaternion: np.ndarray,
    tau: np.ndarray | None = None,
) -> np.ndarray:
    """The base's velocity in the world's axes, from the feet that are on the ground."""
    q, dq = np.asarray(q, dtype=np.float64), np.asarray(dq, dtype=np.float64)
    feet = foot_positions(q)
    feet_velocity = np.einsum("lij,lj->li", leg_jacobians(q), dq.reshape(4, 3))
    # A foot on the ground is still in the world: v_base + w x p + v_relative = 0, in body axes.
    per_foot = -(feet_velocity + np.cross(np.asarray(gyro, dtype=np.float64), feet))
    weights = stance_weights(q, quaternion, tau)
    return body_rotation(quaternion) @ (weights @ per_foot / weights.sum())


class LegOdometry:
    """Call update() with each state message. pose() and pose_at() are safe from other threads."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._position = np.zeros(3)
        self._pose: Pose3D | None = None
        self._last_at: float | None = None
        self._history: deque[tuple[float, Pose3D]] = deque(maxlen=_HISTORY_LENGTH)

    def update(
        self,
        now: float,
        q: np.ndarray,
        dq: np.ndarray,
        gyro: np.ndarray,
        quaternion: np.ndarray,
        tau: np.ndarray | None = None,
    ) -> Pose3D:
        """`now` on the time.monotonic() clock. `tau`, the motors' torques, finds the feet on the
        ground much better than without."""
        roll, pitch, yaw = roll_pitch_yaw(quaternion)
        if self._last_at is None:
            # The base starts as high above the ground as its lowest foot is below it.
            heights = foot_positions(q) @ body_rotation(quaternion)[2]
            self._position = np.array([0.0, 0.0, -float(heights.min())])
        else:
            dt = min(now - self._last_at, 0.05)  # a gap in the messages isn't motion
            if dt > 0:
                self._position = self._position + base_velocity(q, dq, gyro, quaternion, tau) * dt
        self._last_at = now
        x, y, z = (float(value) for value in self._position)
        pose = Pose3D(x, y, z, roll, pitch, yaw)
        with self._lock:
            self._pose = pose
            self._history.append((now, pose))
        return pose

    def pose(self) -> Pose3D | None:
        with self._lock:
            return self._pose

    def pose_at(self, monotonic_s: float) -> Pose3D | None:
        """The pose nearest that time, from the last _HISTORY_LENGTH updates."""
        with self._lock:
            history = list(self._history)
        if not history:
            return None
        times = [entry[0] for entry in history]
        index = min(bisect.bisect_left(times, monotonic_s), len(history) - 1)
        if index > 0 and monotonic_s - times[index - 1] < times[index] - monotonic_s:
            index -= 1
        return history[index][1]
