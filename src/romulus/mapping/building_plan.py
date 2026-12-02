"""A building's plan, when there is one: its walls, for SLAM to match against so it can't drift.

We won't always have a plan, so nothing needs one: without it, SLAM builds its map from nothing,
as before. With one, the map frame is the plan's, the robot starts at a pose given on it, and
each scan is also registered against the plan's walls (mapping/slam.py), which pins x, y and yaw:
what drifted on the stairs (docs/devlog.md, 2026-12-01). Height stays SLAM's own and the floor
tracker's.

A plan is only walls, as faces: a wall drawn in CAD as two parallel lines is two faces, each a
vertical surface the LiDAR can see. Each floor has the height of its floor and of its walls.
Furniture, doors and anything built since are not in it, and parts of it may be wrong: SLAM
ignores what doesn't match, and plans on what it sees, never on the plan.

The file is JSON, in metres, in the plan's frame:

    {"floors": [{"z": 0.0, "height": 2.4, "walls": [[x0, y0, x1, y1], ...]}, ...]}

`from_dxf` (needs ezdxf) reads the walls of one floor from a CAD export.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SAMPLE_M = 0.1
"""Spacing of the points sampled on the walls' faces, along them and up them."""
MARGIN_M = 0.15
"""Left out at the foot and the top of each wall: the floor and the ceiling meet it there."""


@dataclass(frozen=True)
class PlanFloor:
    z: float
    """The floor's height in the plan's frame."""
    height: float
    """Its walls' height above it."""
    walls: np.ndarray = field(default_factory=lambda: np.zeros((0, 4)))
    """N x 4: each wall face from (x0, y0) to (x1, y1), in metres."""


@dataclass(frozen=True)
class BuildingPlan:
    floors: list[PlanFloor]

    def surfaces(self, spacing_m: float = SAMPLE_M) -> tuple[np.ndarray, np.ndarray]:
        """Points on every wall face, N x 3, and their normals, N x 3: horizontal, exact."""
        points, normals = [], []
        for floor in self.floors:
            heights = np.arange(MARGIN_M, floor.height - MARGIN_M + 1e-9, spacing_m) + floor.z
            for x0, y0, x1, y1 in floor.walls:
                length = math.hypot(x1 - x0, y1 - y0)
                if length < 1e-6:
                    continue
                along = np.linspace(0.0, 1.0, max(2, int(math.ceil(length / spacing_m)) + 1))
                xs, ys = x0 + along * (x1 - x0), y0 + along * (y1 - y0)
                face = np.column_stack(
                    [
                        np.repeat(xs, len(heights)),
                        np.repeat(ys, len(heights)),
                        np.tile(heights, len(xs)),
                    ]
                )
                points.append(face)
                normal = np.array([-(y1 - y0), x1 - x0, 0.0]) / length
                normals.append(np.repeat(normal[None], len(face), axis=0))
        if not points:
            return np.zeros((0, 3)), np.zeros((0, 3))
        return np.concatenate(points), np.concatenate(normals)

    def save(self, path: str | Path) -> None:
        data = {
            "floors": [
                {"z": f.z, "height": f.height, "walls": np.round(f.walls, 4).tolist()}
                for f in self.floors
            ]
        }
        Path(path).write_text(json.dumps(data, indent=1))

    @staticmethod
    def load(path: str | Path) -> BuildingPlan:
        data = json.loads(Path(path).read_text())
        return BuildingPlan(
            [
                PlanFloor(
                    float(f["z"]),
                    float(f["height"]),
                    np.asarray(f["walls"], dtype=float).reshape(-1, 4),
                )
                for f in data["floors"]
            ]
        )


def from_dxf(
    path: str | Path,
    layers: list[str],
    z: float = 0.0,
    height: float = 2.5,
    unit_m: float | None = None,
) -> PlanFloor:
    """One floor's walls from a DXF file: the lines and polylines on `layers` (each CAD office
    names them its own way, "MUR", "A-WALL"...: look at the file's layers first). `unit_m` is
    the drawing unit in metres, read from the file's $INSUNITS if not given."""
    import ezdxf  # optional: only to read CAD files

    document = ezdxf.readfile(str(path))
    if unit_m is None:
        unit_m = _INSUNITS_M.get(document.header.get("$INSUNITS", 0))
        if unit_m is None:
            raise ValueError("the DXF doesn't say its unit: give unit_m (0.001 for millimetres)")
    wanted = {name.lower() for name in layers}
    walls = []
    for entity in document.modelspace():
        if entity.dxf.layer.lower() not in wanted:
            continue
        if entity.dxftype() == "LINE":
            start, end = entity.dxf.start, entity.dxf.end
            walls.append((start.x, start.y, end.x, end.y))
        elif entity.dxftype() == "LWPOLYLINE":
            corners = [(x, y) for x, y in entity.get_points("xy")]
            if entity.closed and corners:
                corners.append(corners[0])
            walls += [(*a, *b) for a, b in zip(corners, corners[1:], strict=False)]
        elif entity.dxftype() == "POLYLINE":
            corners = [(point.x, point.y) for point in entity.points()]
            if entity.is_closed and corners:
                corners.append(corners[0])
            walls += [(*a, *b) for a, b in zip(corners, corners[1:], strict=False)]
    return PlanFloor(z, height, np.asarray(walls, dtype=float).reshape(-1, 4) * unit_m)


_INSUNITS_M = {1: 0.0254, 2: 0.3048, 4: 0.001, 5: 0.01, 6: 1.0}
"""DXF $INSUNITS codes: inches, feet, millimetres, centimetres, metres."""
