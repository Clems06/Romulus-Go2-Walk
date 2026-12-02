"""A local elevation map: the ground's height around the robot, kept over time, with a variance.

It is the memory of the learned walking controller (see decision 5): one LiDAR scan only has about
2,000 points, and the ground under the robot is hidden by its own body, so the encoder needs what
was seen on the way there. It is also something we can look at, unlike a network's memory.

The same idea as ANYbotics' elevation_mapping, much simplified:
- The map is a square around the robot, aligned with the map frame. It follows the robot by whole
  cells, and cells that enter it start unknown.
- Each cell keeps the height of the top surface and its variance. A scan's highest point in a cell
  is one measurement, fused with the cell like a one-dimensional Kalman filter.
- A measurement that disagrees with the cell replaces it, with a variance as large as the
  disagreement: the world changed, or odometry drifted. The encoder can see the doubt.
- Moving adds variance to every cell, as the robot's position estimate is less certain the further
  it goes. So old cells count for less than fresh ones.
- Points well above the robot's base are ignored: the robot walks under them.
- **What rays pass over.** A LiDAR ray that reaches a far point passed over every cell on its way
  without hitting anything: the ground there is below the ray. Each cell keeps the lowest such
  bound, its `ceiling`. It matters where the ground itself was never seen: a trench's bottom is
  hidden from the sensor, but the rays to its far wall pass well below its near rim, so the map
  knows it is deep. Needs the sensor's position: update(..., sensor=...).

Known limits, to improve when needed:
- Taking a scan's highest point per cell biases heights up by about one noise level.
- A thin wire above flat ground makes its cell as high as the wire.
- Variance grows with distance only. Slipping, which makes odometry wrong mostly in height, isn't
  modelled: that is what the encoder is meant to learn to correct.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from romulus.interfaces import ElevationGrid, Pose3D


@dataclass(frozen=True)
class ElevationSettings:
    """Starting values for a Go2 with an L1 LiDAR."""

    resolution: float = 0.05
    size_m: float = 4.0
    measurement_noise_m: float = 0.02
    """Standard deviation of one point's height. The L1's is about 2 cm."""
    drift_m_per_m: float = 0.02
    """Standard deviation that odometry adds per metre walked."""
    outlier_sigmas: float = 3.0
    """How far a measurement may be from a cell, in standard deviations, before it replaces it."""
    max_above_base_m: float = 0.2
    """Points higher than this above the base are ignored. The walking policies were trained with
    ground above the base read down to this (romulus.geometry.SCAN_MIN_HEIGHT_M)."""
    ray_step_m: float = 0.025
    ray_end_margin_m: float = 0.15
    """A ray's last stretch before its point is not used: near the hit, it may graze the ground."""
    ray_reach_m: float = 3.0
    """Rays are followed this far from the sensor, horizontally: about the map's half diagonal."""


class LocalElevationMap:
    """Call update() with each scan, in the map frame, and the robot's pose when it was taken."""

    def __init__(self, settings: ElevationSettings | None = None) -> None:
        self.settings = settings or ElevationSettings()
        self.cells = round(self.settings.size_m / self.settings.resolution)
        self.height = np.full((self.cells, self.cells), np.nan)
        """Indexed [row, col], like TraversabilityGrid: row r covers y, col c covers x."""
        self.variance = np.full((self.cells, self.cells), np.nan)
        self.ceiling = np.full((self.cells, self.cells), np.nan)
        """The lowest height a ray passed over each cell at without hitting: the ground is lower."""
        self._center: tuple[int, int] | None = None
        self._last_position: np.ndarray | None = None

    @property
    def origin(self) -> tuple[float, float]:
        """Map-frame (x, y) of the corner of cell [0, 0]."""
        if self._center is None:
            return (0.0, 0.0)
        half = self.cells // 2
        resolution = self.settings.resolution
        return ((self._center[0] - half) * resolution, (self._center[1] - half) * resolution)

    def update(self, pose: Pose3D, points: np.ndarray, sensor: np.ndarray | None = None) -> None:
        """Integrate Nx3 points, already transformed into the map frame. With the sensor's position
        in the map frame, the rays to them also bound the ground they passed over."""
        self._move_to(pose)
        if len(points) == 0:
            return
        if sensor is not None:
            self._carve(np.asarray(sensor, dtype=float), points)
        points = points[points[:, 2] <= pose.z + self.settings.max_above_base_m]

        origin = np.array(self.origin)
        cols, rows = np.floor((points[:, :2] - origin) / self.settings.resolution).astype(int).T
        inside = (rows >= 0) & (rows < self.cells) & (cols >= 0) & (cols < self.cells)
        rows, cols, heights = rows[inside], cols[inside], points[inside, 2]

        measured = np.full((self.cells, self.cells), -np.inf)
        np.maximum.at(measured, (rows, cols), heights)
        self._fuse(measured)

    def grid(self) -> ElevationGrid:
        """A copy of the map, to hand to other parts."""
        x0, y0 = self.origin
        return ElevationGrid(
            self.settings.resolution,
            x0,
            y0,
            self.height.copy(),
            self.variance.copy(),
            self.ceiling.copy(),
        )

    def height_at(self, x: float, y: float) -> tuple[float, float]:
        """Height and variance of the cell under a map-frame point. NaN if unknown or outside."""
        origin = self.origin
        col = int(np.floor((x - origin[0]) / self.settings.resolution))
        row = int(np.floor((y - origin[1]) / self.settings.resolution))
        if not (0 <= row < self.cells and 0 <= col < self.cells):
            return (float("nan"), float("nan"))
        return (float(self.height[row, col]), float(self.variance[row, col]))

    def _move_to(self, pose: Pose3D) -> None:
        position = np.array([pose.x, pose.y])
        if self._last_position is not None:
            walked = float(np.linalg.norm(position - self._last_position))
            self.variance += (self.settings.drift_m_per_m * walked) ** 2
        self._last_position = position

        center = (
            int(np.floor(pose.x / self.settings.resolution)),
            int(np.floor(pose.y / self.settings.resolution)),
        )
        if self._center is not None and center != self._center:
            shift_cols = center[0] - self._center[0]
            shift_rows = center[1] - self._center[1]
            self.height = _shift(self.height, shift_rows, shift_cols)
            self.variance = _shift(self.variance, shift_rows, shift_cols)
            self.ceiling = _shift(self.ceiling, shift_rows, shift_cols)
        self._center = center

    def _carve(self, sensor: np.ndarray, points: np.ndarray) -> None:
        """Lower each cell's ceiling to the lowest ray that passed over it."""
        s = self.settings
        vectors = points - sensor
        lengths = np.linalg.norm(vectors, axis=1)
        usable = lengths > s.ray_end_margin_m + s.ray_step_m
        if not usable.any():
            return
        vectors, lengths = vectors[usable], lengths[usable]
        directions = vectors / lengths[:, None]
        horizontal = np.maximum(np.linalg.norm(directions[:, :2], axis=1), 1e-6)
        # Along each ray, up to the margin before its point and to ray_reach_m horizontally.
        ends = np.minimum(lengths - s.ray_end_margin_m, s.ray_reach_m / horizontal)
        distances = np.arange(1, int(np.ceil(ends.max() / s.ray_step_m)) + 1) * s.ray_step_m
        along = distances[None, :] < ends[:, None]
        ray, sample = np.nonzero(along)
        positions = sensor + directions[ray] * distances[sample, None]
        origin = np.array(self.origin)
        cols, rows = np.floor((positions[:, :2] - origin) / s.resolution).astype(int).T
        inside = (rows >= 0) & (rows < self.cells) & (cols >= 0) & (cols < self.cells)
        lowest = np.full((self.cells, self.cells), np.inf)
        np.minimum.at(lowest, (rows[inside], cols[inside]), positions[inside, 2])
        passed = np.isfinite(lowest)
        self.ceiling[passed] = np.fmin(self.ceiling[passed], lowest[passed])

    def _fuse(self, measured: np.ndarray) -> None:
        noise = self.settings.measurement_noise_m**2
        seen = np.isfinite(measured)
        new = seen & np.isnan(self.height)
        known = seen & ~new

        self.height[new] = measured[new]
        self.variance[new] = noise

        difference = measured[known] - self.height[known]
        variance = self.variance[known]
        agrees = difference**2 <= self.settings.outlier_sigmas**2 * (variance + noise)

        gain = variance / (variance + noise)
        fused_height = self.height[known] + gain * difference
        fused_variance = (1.0 - gain) * variance
        self.height[known] = np.where(agrees, fused_height, measured[known])
        self.variance[known] = np.where(agrees, fused_variance, np.maximum(noise, difference**2))
        # A hit above a cell's ceiling means the ceiling was wrong, or the world changed.
        with np.errstate(invalid="ignore"):
            contradicted = seen & (measured > self.ceiling + 3 * self.settings.measurement_noise_m)
        self.ceiling[contradicted] = np.nan


def _shift(grid: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Move the contents by whole cells, as the map follows the robot. New cells are unknown."""
    shifted = np.full_like(grid, np.nan)
    size_r, size_c = grid.shape
    if abs(rows) >= size_r or abs(cols) >= size_c:
        return shifted
    src_r = slice(max(rows, 0), size_r + min(rows, 0))
    dst_r = slice(max(-rows, 0), size_r + min(-rows, 0))
    src_c = slice(max(cols, 0), size_c + min(cols, 0))
    dst_c = slice(max(-cols, 0), size_c + min(-cols, 0))
    shifted[dst_r, dst_c] = grid[src_r, src_c]
    return shifted
