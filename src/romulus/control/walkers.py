"""Walking controllers: joint targets at 50 Hz from the robot's state and a velocity command.

Which one runs is the profile's `walking` setting (see make_walker):
- "flat": the pretrained flat-ground policy.
- A blind policy (Romulus-Go2-Blind): joints and IMU only.
- The teacher (Romulus-Go2-Teacher), on the classical elevation map: MapScanWalker. It needs no
  encoder, so it is the fallback, and the easiest to explain.
- The teacher with a blind policy to fall back on: GuardedWalker, when the profile names one in
  `walking.fallback`. The blind policy takes over while the map doesn't show the ground ahead.
- The student with the encoder: LearnedWalker, decision 5's controller.

Each has `stand`, `kp`, `kd`, `rate_hz`, reset() and step(gyro, quaternion, q, dq, command), in the
motors' order.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from romulus.config import REPO_ROOT, Profile
from romulus.control.encoder import (
    ENCODER_EVERY,
    SENSOR_TIMEOUT_S,
    ProprioHistory,
    TerrainEncoder,
    image_input,
    map_input,
    proprio_frame,
)
from romulus.control.policy import MjlabPolicy, gravity_in_body
from romulus.geometry import base_to_map, scan_offsets, scan_points
from romulus.interfaces import Camera, ElevationGrid, Lidar, Pose3D, VelocityCommand
from romulus.mapping.elevation import LocalElevationMap
from romulus.robot import go2

STANDING_HEIGHT_M = 0.3  # stands in for unknown ground in the teacher's scan


class _MapFromLidar:
    """Keeps a local elevation map from the LiDAR's newest scans, at the robot's believed pose."""

    def __init__(self, lidar: Lidar | None, clock: Callable[[], float] = time.monotonic) -> None:
        self.lidar, self.clock = lidar, clock
        self.reset()

    def reset(self) -> None:
        self.map = LocalElevationMap()
        self.last_scan_at = -np.inf
        self._stamp: float | None = None

    def update(self, pose: Pose3D) -> None:
        cloud = self.lidar.scan() if self.lidar is not None else None
        if cloud is None or cloud.stamp == self._stamp:
            return
        self._stamp = cloud.stamp
        self.last_scan_at = self.clock()
        sensor = base_to_map(pose, np.array([go2.LIDAR_POSITION]))[0]
        self.map.update(pose, base_to_map(pose, go2.lidar_to_base(cloud.points)), sensor)


def _scan_cells(grid: ElevationGrid, pose: Pose3D):
    """The map cell under each scan point, and which are inside the map."""
    points = scan_points(pose)
    cols = np.floor((points[:, 0] - grid.origin_x) / grid.resolution).astype(int)
    rows = np.floor((points[:, 1] - grid.origin_y) / grid.resolution).astype(int)
    n_rows, n_cols = grid.height.shape if grid.height.size else (0, 0)
    inside = (rows >= 0) & (rows < n_rows) & (cols >= 0) & (cols < n_cols)
    return rows, cols, inside


def scan_from_map(grid: ElevationGrid, pose: Pose3D) -> np.ndarray:
    """The teacher's height scan, read from the map.

    Each point reads the lowest ground of its cell and the four next to it. The map keeps the
    highest point per cell, so a cell straddling a trench's rim reads the rim: without this, a 30 cm
    trench reads 20 cm wide, which the teacher tries to cross.

    Where no ground was seen, the point is taken level with the known ones (their median, or the
    standing height), unless LiDAR rays passed lower over it: then at the lowest ray. A trench's
    hidden bottom so reads as deep, while the ground hidden under the robot reads level, not at the
    rays above it.
    """
    rows, cols, _ = _scan_cells(grid, pose)
    n = len(rows)
    ground = np.full(n, np.nan)
    ceiling = np.full(n, np.nan)
    if grid.height.size:
        n_rows, n_cols = grid.height.shape
        for dr, dc in ((0, 0), (0, 1), (0, -1), (1, 0), (-1, 0)):
            r, c = rows + dr, cols + dc
            inside = (r >= 0) & (r < n_rows) & (c >= 0) & (c < n_cols)
            seen = np.full(n, np.nan)
            seen[inside] = grid.height[r[inside], c[inside]]
            ground = np.fmin(ground, seen)
            if grid.ceiling is not None:
                bound = np.full(n, np.nan)
                bound[inside] = grid.ceiling[r[inside], c[inside]]
                ceiling = np.fmin(ceiling, bound)
    heights = pose.z - ground
    known = ~np.isnan(heights)
    level = float(np.median(heights[known])) if known.any() else STANDING_HEIGHT_M
    with np.errstate(invalid="ignore"):
        below_rays = np.where(np.isnan(ceiling), -np.inf, pose.z - ceiling)
    heights[~known] = np.maximum(level, below_rays[~known])
    return heights


def ground_ahead_seen(grid: ElevationGrid, pose: Pose3D) -> float:
    """The share of the scan's points ahead of the base whose ground the map knows, seen or bounded
    by rays: what the teacher can trust of where it is about to step."""
    rows, cols, inside = _scan_cells(grid, pose)
    ahead = scan_offsets()[:, 0] > 0.0
    known = np.zeros(len(rows), dtype=bool)
    if inside.any():
        seen = ~np.isnan(grid.height[rows[inside], cols[inside]])
        if grid.ceiling is not None:
            seen |= ~np.isnan(grid.ceiling[rows[inside], cols[inside]])
        known[inside] = seen
    return float(known[ahead].mean())


class MapScanWalker:
    """The teacher, with its height scan read from the classical elevation map."""

    def __init__(self, policy: MjlabPolicy, lidar: Lidar | None, pose: Callable[[], Pose3D]):
        self.policy, self._pose = policy, pose
        self.stand, self.kp, self.kd, self.rate_hz = (
            policy.stand,
            policy.kp,
            policy.kd,
            policy.rate_hz,
        )
        self._map = _MapFromLidar(lidar)

    def reset(self) -> None:
        self.policy.reset()
        self._map.reset()

    def step(self, gyro, quaternion, q, dq, command: VelocityCommand) -> np.ndarray:
        pose = self._pose()
        self._map.update(pose)
        scan = scan_from_map(self._map.map.grid(), pose)
        return self.policy.step(gyro, quaternion, q, dq, command, scan)


class GuardedWalker:
    """The teacher on the map while the map shows the ground ahead, else a blind policy.

    When the LiDAR is blocked in front, degraded or dead, the teacher would be fed level ground
    where there may be a step or a trench: the blind policy, which walks by feel, is safer. It takes
    over when less than BLIND_BELOW of the ground ahead is known, and hands back once more than
    SEEING_ABOVE has been, for SEEING_FOR_S. Both policies keep the same last action and gait
    phase, whichever acts, so the switch is seamless.
    """

    BLIND_BELOW = 0.6
    SEEING_ABOVE = 0.8
    SEEING_FOR_S = 1.0

    def __init__(self, seeing: MapScanWalker, blind: MjlabPolicy) -> None:
        if seeing.policy.needs_height_scan is False or blind.needs_height_scan:
            raise ValueError("GuardedWalker needs a teacher and a blind policy")
        self.seeing, self.blind = seeing, blind
        self.stand, self.kp, self.kd, self.rate_hz = (
            seeing.stand,
            seeing.kp,
            seeing.kd,
            seeing.rate_hz,
        )
        self.reset()

    def reset(self) -> None:
        self.seeing.reset()
        self.blind.reset()
        self.is_blind = False
        self.coverage = 1.0
        self.blind_steps = 0
        self._seeing_steps = 0

    def step(self, gyro, quaternion, q, dq, command: VelocityCommand) -> np.ndarray:
        pose = self.seeing._pose()
        self.seeing._map.update(pose)
        grid = self.seeing._map.map.grid()
        self.coverage = ground_ahead_seen(grid, pose)
        if self.coverage < self.BLIND_BELOW:
            self.is_blind, self._seeing_steps = True, 0
        elif self.coverage > self.SEEING_ABOVE:
            self._seeing_steps += 1
            if self._seeing_steps >= self.SEEING_FOR_S * self.rate_hz:
                self.is_blind = False
        if self.is_blind:
            self.blind_steps += 1
            targets = self.blind.step(gyro, quaternion, q, dq, command)
            self.seeing.policy.advance(self.blind.last_action)
        else:
            scan = scan_from_map(grid, pose)
            targets = self.seeing.policy.step(gyro, quaternion, q, dq, command, scan)
            self.blind.advance(self.seeing.policy.last_action)
        return targets


class LearnedWalker:
    """The student policy on the terrain encoder's outputs, from the robot's own sensors.

    Steps happen in the same order as in training (learning/encoder/rollout.py): the encoder runs
    every ENCODER_EVERY steps, before the current joints join its history. Sensors count as failed
    when silent for SENSOR_TIMEOUT_S by `clock`: the wall clock on the robot, simulated time in a
    simulation that runs slower or faster than real time.
    """

    def __init__(
        self,
        policy: MjlabPolicy,
        encoder: TerrainEncoder,
        lidar: Lidar | None,
        camera: Camera | None,
        pose: Callable[[], Pose3D],
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not policy.needs_terrain:
            raise ValueError(
                "LearnedWalker needs a student policy, which takes the encoder's outputs"
            )
        self.policy, self.encoder, self.camera, self._pose = policy, encoder, camera, pose
        self.clock = clock
        self.stand, self.kp, self.kd, self.rate_hz = (
            policy.stand,
            policy.kp,
            policy.kd,
            policy.rate_hz,
        )
        self._map = _MapFromLidar(lidar, clock)
        self.history = ProprioHistory()
        self.reset()

    def reset(self) -> None:
        self.policy.reset()
        self.encoder.reset()
        self._map.reset()
        self.history.reset()
        self._steps = 0
        self._targets = self.stand.copy()
        self._last_frame_at = -np.inf
        self.terrain: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        """The encoder's latest heights, standard deviations and class probabilities."""

    def step(self, gyro, quaternion, q, dq, command: VelocityCommand) -> np.ndarray:
        pose = self._pose()
        self._map.update(pose)
        if self._steps % ENCODER_EVERY == 0:
            self.terrain = self.encoder(*self._encoder_inputs(pose))
        self.history.add(
            proprio_frame(gyro, gravity_in_body(quaternion), q, dq, self._targets, self.stand)
        )
        self._steps += 1
        self._targets = self.policy.step(gyro, quaternion, q, dq, command, *self.terrain)
        return self._targets

    def _encoder_inputs(self, pose: Pose3D):
        now = self.clock()
        frame = self.camera.frame() if self.camera is not None else None
        if frame is not None and frame.stamp != getattr(self, "_frame_stamp", None):
            self._frame_stamp = frame.stamp
            self._last_frame_at = now
        present = np.array(
            [
                now - self._map.last_scan_at <= SENSOR_TIMEOUT_S,
                now - self._last_frame_at <= SENSOR_TIMEOUT_S,
            ],
            dtype=np.float32,
        )
        rgb = frame.rgb if frame is not None and present[1] else None
        return map_input(self._map.map.grid(), pose), image_input(rgb), self.history.get(), present


def make_walker(
    profile: Profile,
    pose: Callable[[], Pose3D],
    lidar: Lidar | None = None,
    camera: Camera | None = None,
    make_camera: Callable[[], Camera] | None = None,
):
    """The profile's walking controller. Sensors are only used by the ones that need them.

    make_camera is called only for a student, the one walker that reads images: a DDS camera
    subscriber decodes every 1.2 MB frame in Python, 15 times a second, whether read or not, and
    that slows every thread of the process."""
    if profile.walking_policy == "flat":
        from romulus.control.walking import WalkingPolicy

        return WalkingPolicy()
    policy = MjlabPolicy(_path(profile.walking_policy))
    if policy.needs_terrain:
        if not profile.walking_encoder:
            raise ValueError(f"{profile.walking_policy} is a student: it needs walking_encoder")
        encoder = TerrainEncoder(_path(profile.walking_encoder))
        if camera is None and make_camera is not None:
            camera = make_camera()
        return LearnedWalker(policy, encoder, lidar, camera, pose)
    if policy.needs_height_scan:
        walker = MapScanWalker(policy, lidar, pose)
        if profile.walking_fallback:
            return GuardedWalker(walker, MjlabPolicy(_path(profile.walking_fallback)))
        return walker
    return policy


def _path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path
