"""LiDAR SLAM for the Go2: each scan is registered against the map built so far.

On the real robot, our low-level walking policy replaces Unitree's sport mode, and with it the
onboard odometry. What is left drifts: legs slip, and the IMU's yaw wanders. Over Track 1B's 20 m,
a few percent of drift puts the robot a metre off, enough to miss a gap in a wall. So the pose comes
from the LiDAR, with odometry as its starting guess.

How it works, per scan:
- **Prediction.** The pose moves as odometry says it did since the last scan. Roll and pitch are
  the IMU's, which measures gravity, so they don't drift: only x, y, z and yaw are estimated.
- **Registration.** Point-to-plane ICP of the scan against the map near the robot, refining
  x, y, z and yaw. The prediction stays in as a soft prior, so that a direction the scan can't
  pin down, along a featureless corridor or on flat ground, stays where odometry puts it.
- **Map.** 5 cm voxels, each keeping the mean of the points that fell in it, from registered
  scans only, and how often the LiDAR was below it: a ceiling, or a slab's underside, which must
  not be taken for the floor above (mapping/floors.py). It is the Map3D the planner's grid is
  built from.
- **Submap.** Registration matches against the map within 10 m, with a normal per point. It is
  rebuilt when the robot has moved or turned enough since the last rebuild. In a building
  (`ignore_ceilings`), ceilings and slabs' undersides, horizontal and seen from below, are left
  out: upstairs, the floor's points would match its slab's underside, seen from downstairs 20 cm
  lower, and drag the height down by as much (docs/devlog.md, 2026-11-30).

- **A building's plan**, if there is one (mapping/building_plan.py): its walls are matched too,
  as a second map that never drifts. The map frame is then the plan's, from a start pose on it.
  Matches farther than `max_match_m` from a wall are ignored, as for the map, so walls the plan
  gets wrong by more than that, or lacks, do no harm.

The same idea as KISS-ICP or the scan-to-map step of LIO-SAM, much simplified, in numpy and scipy.
The organizers list point_lio_unilidar for the L1, which is a ROS 1 package: see mapping/README.md.

Known limits, to improve when needed:
- No loop closure: drift that registration misses stays.
- Scans aren't deskewed: at 0.5 m/s, the robot moves 4.5 cm during an 11 Hz scan.
- Moving objects stay in the map.
- A scan that matches badly (too few matches) is not added to the map, and the pose follows
  odometry until scans match again.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.spatial import cKDTree

from romulus.interfaces import Map3D, PointCloud, Pose3D, RobotState
from romulus.mapping.building_plan import BuildingPlan
from romulus.robot import go2

_KEY_OFFSET = 1 << 20  # voxel indices from -2^20 to 2^20, so +-52 km at 5 cm
FROM_BELOW_M = 0.05
"""A point this far above the LiDAR was seen from below."""
START_SNAPS = 5
"""Registrations of the first scan against the plan alone, each from the last one's result."""
START_MIN_MATCHES = 50
"""One scan sees few walls: enough to snap to, not to map with."""
START_PRIOR = (1.0, 0.4)
"""How far, in metres and radians, the start pose may be from where the plan's walls say."""
CEILING_NORMAL_Z = 0.7
"""Seen from below, with a normal this close to vertical: a ceiling or a slab's underside."""


@dataclass(frozen=True)
class SlamSettings:
    voxel_m: float = 0.05
    scan_voxel_m: float = 0.1
    """Scans are thinned to one point per voxel this size before registration."""
    min_range_m: float = 0.3
    max_range_m: float = 12.0
    submap_radius_m: float = 10.0
    submap_every_m: float = 0.5
    submap_every_rad: float = 0.25
    normal_neighbours: int = 10
    max_planarity: float = 0.3
    """Map points whose neighbourhood is less flat than this (smallest over middle eigenvalue)
    have no reliable normal, and are not matched against."""
    iterations: int = 12
    max_match_m: tuple[float, float] = (0.5, 0.15)
    """Matches farther than this are ignored: from the first iteration to the last."""
    huber_m: float = 0.05
    prior_position_m: float = 0.05
    """How far registration may move the pose from the prediction, per scan, before it costs."""
    prior_yaw_rad: float = 0.02
    min_matches: int = 150
    ignore_ceilings: bool = False
    """Leave ceilings out of registration: for buildings of several floors. Not outdoors: "seen
    from below" only means above the LiDAR, which is also true of the ground up a slope ahead."""
    plan_weight: float = 1.0
    """How much a match on a plan's wall counts against a match on the map."""


class ScanMatchingSlam:
    """Implements Slam. The map frame is the odometry frame at the first update, or with a plan,
    the plan's frame, where the robot starts at `start`."""

    def __init__(
        self,
        settings: SlamSettings | None = None,
        plan: BuildingPlan | None = None,
        start: Pose3D | None = None,
    ) -> None:
        self.settings = settings or SlamSettings()
        self._start = start
        self._plan: tuple[cKDTree, np.ndarray, np.ndarray] | None = None
        if plan is not None:
            points, normals = plan.surfaces()
            if len(points):
                self._plan = (cKDTree(points), points, normals)
        self.last_plan_matches = 0
        """Of last_matches, how many were on the plan's walls."""
        self._estimate: Pose3D | None = None
        self._last_odom: Pose3D | None = None
        self._last_stamp: float | None = None
        self._voxels = _VoxelMap(self.settings.voxel_m)
        self._submap: _Submap | None = None
        self._submap_pose: Pose3D | None = None
        self.last_matches = 0
        """Matched points in the last registration, 0 if it was skipped."""
        self.failed_scans = 0

    @property
    def pose(self) -> Pose3D | None:
        """The latest estimate, as returned by update()."""
        return self._estimate

    def update(self, state: RobotState, cloud: PointCloud | None = None) -> Pose3D:
        odom = state.odom
        if self._estimate is None:
            start = self._start
            self._estimate = (
                odom
                if start is None
                else replace(odom, x=start.x, y=start.y, z=start.z, yaw=start.yaw)
            )
        else:
            self._estimate = _predict(self._estimate, self._last_odom, odom)
        self._last_odom = odom

        if cloud is not None and cloud.stamp != self._last_stamp:
            self._last_stamp = cloud.stamp
            self._integrate(cloud.points)
        return self._estimate

    def map(self) -> Map3D | None:
        points = self._voxels.points()
        if len(points) == 0:
            return None
        return Map3D(self._last_stamp or 0.0, points, self._voxels.from_below())

    def _integrate(self, sensor_points: np.ndarray) -> None:
        s = self.settings
        distance = np.linalg.norm(sensor_points, axis=1)
        in_range = (distance >= s.min_range_m) & (distance <= s.max_range_m)
        points = go2.lidar_to_base(sensor_points[in_range])
        if len(points) == 0:
            return

        if self._submap is None:
            if self._plan is not None:
                # The start pose is someone's click on the plan: snap it to the walls before the
                # first scan goes into the map, or the map and the plan disagree from then on.
                sparse = _thin(points, s.scan_voxel_m)
                for _ in range(START_SNAPS):
                    estimate, matches = self._register(sparse, START_PRIOR, START_MIN_MATCHES)
                    if matches >= START_MIN_MATCHES:
                        self._estimate = estimate
            self._add(self._estimate, points)
            self._rebuild_submap()
            return

        sparse = _thin(points, s.scan_voxel_m)
        estimate, matches = self._register(sparse)
        self.last_matches = matches
        if matches < s.min_matches:
            self.failed_scans += 1
            return
        self._estimate = estimate
        self._add(estimate, points)

        moved = np.hypot(estimate.x - self._submap_pose.x, estimate.y - self._submap_pose.y)
        turned = abs(_wrap(estimate.yaw - self._submap_pose.yaw))
        if moved > s.submap_every_m or turned > s.submap_every_rad:
            self._rebuild_submap()

    def _add(self, pose: Pose3D, points: np.ndarray) -> None:
        in_map = _to_map(pose, points)
        sensor = _to_map(pose, np.array([go2.LIDAR_POSITION]))[0]
        self._voxels.add(in_map, in_map[:, 2] > sensor[2] + FROM_BELOW_M)

    def _rebuild_submap(self) -> None:
        s = self.settings
        points, below = self._voxels.points(), self._voxels.from_below()
        near = np.hypot(points[:, 0] - self._estimate.x, points[:, 1] - self._estimate.y)
        near = near < s.submap_radius_m
        self._submap = _Submap(points[near], s)
        if s.ignore_ceilings:
            ceiling = below[near] & (np.abs(self._submap.normals[:, 2]) > CEILING_NORMAL_Z)
            self._submap.planar &= ~ceiling
        self._submap_pose = self._estimate

    def _register(
        self,
        points: np.ndarray,
        prior_m_rad: tuple[float, float] | None = None,
        min_matches: int | None = None,
    ) -> tuple[Pose3D, int]:
        """Gauss-Newton on x, y, z and yaw, from the prediction, with it as a prior: by default
        the settings', or (position, yaw) as given."""
        s = self.settings
        position_m, yaw_rad = prior_m_rad or (s.prior_position_m, s.prior_yaw_rad)
        min_matches = s.min_matches if min_matches is None else min_matches
        prior = np.array([self._estimate.x, self._estimate.y, self._estimate.z, self._estimate.yaw])
        state = prior.copy()
        tilt = _tilt(self._estimate)
        local = points @ tilt.T  # base frame rotated by roll and pitch: yaw and position remain
        prior_info = np.array([1 / position_m**2] * 3 + [1 / yaw_rad**2])
        matches = 0
        for iteration in range(s.iterations):
            fraction = iteration / max(1, s.iterations - 1)
            max_match = s.max_match_m[0] + (s.max_match_m[1] - s.max_match_m[0]) * fraction
            c, si = np.cos(state[3]), np.sin(state[3])
            rotated = np.column_stack(
                [
                    c * local[:, 0] - si * local[:, 1],
                    si * local[:, 0] + c * local[:, 1],
                    local[:, 2],
                ]
            )
            moved = rotated + state[:3]
            if self._submap is not None:
                distance, index = self._submap.tree.query(moved, distance_upper_bound=max_match)
                found = np.isfinite(distance)
                index = index[found]
                usable = self._submap.planar[index]
                found_idx = np.nonzero(found)[0][usable]
                index = index[usable]
                normals = self._submap.normals[index]
                targets = self._submap.points[index]
            else:  # the first scan, against the plan alone
                found_idx = np.zeros(0, dtype=int)
                normals = targets = np.zeros((0, 3))
            trust = np.ones(len(found_idx))
            plan_matches = 0
            if self._plan is not None:
                tree, wall_points, wall_normals = self._plan
                distance, on_wall = tree.query(moved, distance_upper_bound=max_match)
                hit = np.isfinite(distance)
                plan_matches = int(hit.sum())
                found_idx = np.concatenate([found_idx, np.nonzero(hit)[0]])
                normals = np.concatenate([normals, wall_normals[on_wall[hit]]])
                targets = np.concatenate([targets, wall_points[on_wall[hit]]])
                trust = np.concatenate([trust, np.full(plan_matches, s.plan_weight)])
            matches = len(found_idx)
            self.last_plan_matches = plan_matches
            if matches < min_matches:
                return self._estimate, matches

            residual = np.einsum("ij,ij->i", normals, moved[found_idx] - targets)
            d_yaw = np.column_stack([-rotated[found_idx, 1], rotated[found_idx, 0]])
            jacobian = np.column_stack([normals, np.einsum("ij,ij->i", normals[:, :2], d_yaw)])
            weight = trust * np.minimum(1.0, s.huber_m / np.maximum(np.abs(residual), 1e-9))
            # The scan's points are not independent measurements: one weight for all of them,
            # scaled so that the prior keeps its meaning whatever the number of matches.
            scale = 1.0 / (s.huber_m**2 * max(1.0, matches / 100.0))
            h = scale * (jacobian * weight[:, None]).T @ jacobian + np.diag(prior_info)
            g = scale * (jacobian * weight[:, None]).T @ residual
            difference = state - prior
            difference[3] = _wrap(difference[3])
            g += prior_info * difference
            step = -np.linalg.solve(h, g)
            state += step
            if np.abs(step[:3]).max() < 1e-4 and abs(step[3]) < 1e-4:
                break
        estimate = replace(
            self._estimate,
            x=float(state[0]),
            y=float(state[1]),
            z=float(state[2]),
            yaw=float(_wrap(state[3])),
        )
        return estimate, matches


class _Submap:
    def __init__(self, points: np.ndarray, settings: SlamSettings) -> None:
        self.points = points
        self.tree = cKDTree(points)
        k = min(settings.normal_neighbours, len(points))
        _, neighbours = self.tree.query(points, k=k)
        if k == 1:
            neighbours = neighbours[:, None]
        groups = points[neighbours]  # N x k x 3
        centred = groups - groups.mean(axis=1, keepdims=True)
        covariance = np.einsum("nki,nkj->nij", centred, centred) / k
        values, vectors = np.linalg.eigh(covariance)
        self.normals = vectors[:, :, 0]
        with np.errstate(invalid="ignore", divide="ignore"):
            planarity = values[:, 0] / values[:, 1]
        self.planar = (planarity < settings.max_planarity) & (k >= 5)


class _VoxelMap:
    """The mean of the points in each voxel, growing as scans are added, and how many of them were
    seen from below."""

    def __init__(self, size: float) -> None:
        self.size = size
        self._index: dict[int, int] = {}
        self._sums = np.zeros((1024, 3))
        self._counts = np.zeros(1024)
        self._below = np.zeros(1024)
        self._cache: np.ndarray | None = None

    def add(self, points: np.ndarray, below: np.ndarray | None = None) -> None:
        keys = _keys(points, self.size)
        unique, inverse = np.unique(keys, return_inverse=True)
        slots = np.empty(len(unique), dtype=np.int64)
        for i, key in enumerate(unique.tolist()):
            slot = self._index.get(key)
            if slot is None:
                slot = len(self._index)
                self._index[key] = slot
            slots[i] = slot
        needed = len(self._index)
        if needed > len(self._counts):
            old, capacity = len(self._counts), max(needed, 2 * len(self._counts))
            sums, counts, under = np.zeros((capacity, 3)), np.zeros(capacity), np.zeros(capacity)
            sums[:old], counts[:old], under[:old] = self._sums, self._counts, self._below
            self._sums, self._counts, self._below = sums, counts, under
        point_slots = slots[inverse.ravel()]
        np.add.at(self._sums, point_slots, points)
        np.add.at(self._counts, point_slots, 1.0)
        if below is not None:
            np.add.at(self._below, point_slots, below.astype(float))
        self._cache = None

    def points(self) -> np.ndarray:
        if self._cache is None:
            n = len(self._index)
            self._cache = self._sums[:n] / self._counts[:n, None]
        return self._cache

    def from_below(self) -> np.ndarray:
        """Per voxel, whether most of its points were seen from below."""
        n = len(self._index)
        return self._below[:n] > 0.5 * self._counts[:n]


def _keys(points: np.ndarray, size: float) -> np.ndarray:
    index = np.floor(points / size).astype(np.int64) + _KEY_OFFSET
    return (index[:, 0] << 42) | (index[:, 1] << 21) | index[:, 2]


def _thin(points: np.ndarray, size: float) -> np.ndarray:
    _, first = np.unique(_keys(points, size), return_index=True)
    return points[first]


def _tilt(pose: Pose3D) -> np.ndarray:
    """Pitch then roll, as in geometry.rotation without the yaw."""
    cr, sr = np.cos(pose.roll), np.sin(pose.roll)
    cp, sp = np.cos(pose.pitch), np.sin(pose.pitch)
    pitch = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    roll = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    return pitch @ roll


def _to_map(pose: Pose3D, points: np.ndarray) -> np.ndarray:
    c, s = np.cos(pose.yaw), np.sin(pose.yaw)
    local = points @ _tilt(pose).T
    return np.column_stack(
        [
            pose.x + c * local[:, 0] - s * local[:, 1],
            pose.y + s * local[:, 0] + c * local[:, 1],
            pose.z + local[:, 2],
        ]
    )


def _predict(estimate: Pose3D, last: Pose3D, odom: Pose3D) -> Pose3D:
    """Apply odometry's motion since `last`, in its own heading frame, to the estimate."""
    dx, dy = odom.x - last.x, odom.y - last.y
    c, s = np.cos(last.yaw), np.sin(last.yaw)
    forward, left = c * dx + s * dy, -s * dx + c * dy
    c, s = np.cos(estimate.yaw), np.sin(estimate.yaw)
    return Pose3D(
        x=float(estimate.x + c * forward - s * left),
        y=float(estimate.y + s * forward + c * left),
        z=float(estimate.z + (odom.z - last.z)),
        roll=odom.roll,
        pitch=odom.pitch,
        yaw=float(_wrap(estimate.yaw + _wrap(odom.yaw - last.yaw))),
    )


def _wrap(angle: float) -> float:
    return (angle + np.pi) % (2 * np.pi) - np.pi
