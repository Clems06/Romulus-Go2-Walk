"""The contract between the parts of the stack.

Parts only depend on this file, never on each other's internals, so each one
can be developed and tested in parallel. Changing it affects everyone: say so
in the PR and get a review from each part that uses what you changed.

Conventions: SI units, right-handed frames, x forward, y left, z up, yaw in
radians. Timestamps are seconds on the robot's clock.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

# --- Data -------------------------------------------------------------------


@dataclass(frozen=True)
class Pose3D:
    """Pose of the robot base in the map frame. Angles are intrinsic Z-Y-X (yaw, pitch, roll)."""

    x: float
    y: float
    z: float = 0.0
    roll: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0


@dataclass(frozen=True)
class VelocityCommand:
    """Base velocity in the robot frame."""

    vx: float = 0.0
    vy: float = 0.0
    wz: float = 0.0


@dataclass(frozen=True)
class RobotState:
    stamp: float
    odom: Pose3D
    joint_positions: np.ndarray | None = None
    joint_velocities: np.ndarray | None = None


@dataclass(frozen=True)
class PointCloud:
    """One sensor scan: Nx3 array of points in the sensor's frame (radar on the Go2)."""

    stamp: float
    points: np.ndarray
    received_at: float | None = None
    """When it arrived, on the time.monotonic() clock, if it came over a network. With a robot's
    state_at(), this gives where the robot was when the scan was taken, not when it is used."""


@dataclass(frozen=True)
class RGBDFrame:
    """HxWx3 uint8 image, and HxW depth in metres aligned to it if available (0 = no data)."""

    stamp: float
    rgb: np.ndarray
    depth: np.ndarray | None = None


@dataclass(frozen=True)
class Map3D:
    """The accumulated world, and the map of record: Nx3 array of points in the map frame."""

    stamp: float
    points: np.ndarray
    from_below: np.ndarray | None = None
    """Per point, whether the LiDAR was mostly below it when it saw it: a ceiling, the underside
    of a slab. No ground to stand on. None if the map doesn't say."""


# Values of TraversabilityGrid.cells. Values between FREE and BLOCKED are walking costs, where a
# grid has them (mapping/traversability.build_cost_grid): the higher, the harder to walk on.
UNKNOWN = -1
FREE = 0
BLOCKED = 100


@dataclass(frozen=True)
class TraversabilityGrid:
    """Where the robot can walk, derived from a Map3D. Arrays are indexed [row, col].

    Column c, row r covers x in origin_x + c * resolution, and y likewise with r.
    `height` is the ground elevation in metres, NaN where unknown.
    """

    resolution: float
    origin_x: float
    origin_y: float
    height: np.ndarray
    cells: np.ndarray
    level: int = 0
    """Which floor of a building the grid is of (mapping/floors.py), from 0 for the first one the
    robot stood on. BETWEEN_FLOORS on stairs. A grid of one floor ignores the others' points."""
    ground_z: float = 0.0
    """That floor's height in the map frame: where a camera ray meets the floor."""


BETWEEN_FLOORS = -1


@dataclass(frozen=True)
class MapProgress:
    """Where the robot is on a building's map and what it is doing (missions/map_reach.py), for
    whoever watches. Points on the map are in its image's pixels; in the world, in metres."""

    robot_px: np.ndarray
    ahead_px: np.ndarray
    """A metre ahead of the robot, on the map: which way it faces."""
    route_px: np.ndarray
    """N x 2: the route on the map from the robot to the goal."""
    route_world: np.ndarray
    """The same route where the map is in the world: N x 2."""
    place: str
    next_px: np.ndarray | None
    """The next door on the route, or None in the goal's place."""
    blocked_px: np.ndarray
    """M x 2: openings found shut."""
    goal_px: np.ndarray
    status: str


@dataclass(frozen=True)
class ElevationGrid:
    """The ground's height around the robot, from recent scans, indexed [row, col] like a
    TraversabilityGrid. `height` and `variance` are in metres and square metres, NaN where unknown.
    The variance grows with disagreeing measurements and with distance walked since the last one.
    """

    resolution: float
    origin_x: float
    origin_y: float
    height: np.ndarray
    variance: np.ndarray
    ceiling: np.ndarray | None = None
    """Where the ground wasn't seen but LiDAR rays passed over it: it is below this height, in
    metres. NaN where no ray passed."""


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    position: tuple[float, float, float] | None = None
    """Position in the map frame, when depth is available."""


# --- Parts ------------------------------------------------------------------


class Robot(Protocol):
    """A robot or simulator. Missions cannot tell which one they are driving."""

    def state(self) -> RobotState: ...

    def send_velocity(self, command: VelocityCommand) -> None: ...

    def wait(self, seconds: float) -> None:
        """Let time pass. A simulated clock can advance without sleeping."""
        ...

    def stop(self) -> None:
        """Bring the robot to a controlled stop. Must be safe to call at any time."""
        ...

    # Optional, for robots whose sensors arrive over a network:
    # def state_at(self, monotonic_s: float) -> RobotState:
    #     """The state at that time on the time.monotonic() clock, from a short history."""


class Lidar(Protocol):
    def scan(self) -> PointCloud | None:
        """Return the newest scan, or None if there hasn't been one yet."""
        ...


class Camera(Protocol):
    def frame(self) -> RGBDFrame | None:
        """Return the newest frame, or None if there hasn't been one yet."""
        ...


class Slam(Protocol):
    def update(self, state: RobotState, cloud: PointCloud | None = None) -> Pose3D:
        """Integrate new data and return the current estimated pose."""
        ...

    def map(self) -> Map3D | None: ...


class Planner(Protocol):
    def plan(
        self, pose: Pose3D, goal: Pose3D, grid: TraversabilityGrid | None = None
    ) -> VelocityCommand:
        """Return the velocity to apply now to progress towards the goal."""
        ...


class Detector(Protocol):
    def detect(self, frame: RGBDFrame) -> list[Detection]: ...


class Viewer(Protocol):
    """Shows what the robot believes. Must never affect the robot's behaviour."""

    def log_pose(self, stamp: float, pose: Pose3D) -> None: ...

    def log_joints(self, stamp: float, positions: np.ndarray) -> None: ...

    def log_goal(self, stamp: float, goal: Pose3D) -> None: ...

    def log_map(self, stamp: float, world: Map3D) -> None: ...

    def log_grid(self, stamp: float, grid: TraversabilityGrid) -> None: ...

    def log_elevation(self, stamp: float, elevation: ElevationGrid) -> None: ...

    def log_path(self, stamp: float, path: np.ndarray) -> None:
        """The route the robot is following: N x 2 or N x 3 points in the map frame."""
        ...

    def log_detections(self, stamp: float, detections: list[Detection]) -> None: ...

    def log_map_image(self, image: np.ndarray, outlines: list[np.ndarray]) -> None:
        """A building's map, H x W x 3, and its places' outlines (each N x 2 pixels)."""
        ...

    def log_map_progress(self, stamp: float, progress: MapProgress) -> None: ...
