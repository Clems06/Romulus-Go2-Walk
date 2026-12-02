"""The terrain encoder of decision 5: what is under and around the robot, from every sensor it has.

It runs at ENCODER_HZ, from:
- a crop of the local elevation map, turned with the robot's heading,
- a small camera image,
- the last HISTORY_STEPS frames of joints and IMU, at the policy's rate,
- whether the LiDAR and camera sent anything lately.

It outputs, at each point of the walking policy's height scan: the base's height above the ground,
how sure it is, and the terrain class (learning/encoder/scenes.py). A GRU keeps state between calls.

The network is trained in learning/encoder/ and runs here from ONNX. The inputs are built by the
functions below, in training and on the robot alike.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from romulus.geometry import SCAN_COLS, SCAN_ROWS
from romulus.interfaces import ElevationGrid, Pose3D

ENCODER_HZ = 10.0
ENCODER_EVERY = 5  # policy steps, at 50 Hz
HISTORY_STEPS = 25  # 0.5 s at the policy's 50 Hz
PROPRIO_SIZE = 42  # gyro 3, gravity 3, joint offsets 12, joint speeds 12, last targets 12
CROP_ROWS, CROP_COLS = 28, 40  # 1.4 m x 2.0 m, around the height scan's 1.0 m x 1.6 m
CROP_RESOLUTION_M = 0.05
IMAGE_HEIGHT, IMAGE_WIDTH = 90, 160
SCAN_POINTS = SCAN_ROWS * SCAN_COLS
CLASSES = 3  # solid, water, slippery
STATE_SIZE = 64
UNKNOWN_STD_M = 1.0
SENSOR_TIMEOUT_S = 0.5


def crop_offsets() -> np.ndarray:
    """The crop's cell centres in the base's heading frame: CROP_ROWS * CROP_COLS x 2, by rows."""
    x = (np.arange(CROP_COLS) - (CROP_COLS - 1) / 2) * CROP_RESOLUTION_M
    y = (np.arange(CROP_ROWS) - (CROP_ROWS - 1) / 2) * CROP_RESOLUTION_M
    grid_x, grid_y = np.meshgrid(x, y, indexing="xy")
    return np.column_stack([grid_x.ravel(), grid_y.ravel()])


_CROP = crop_offsets()


def map_input(grid: ElevationGrid | None, pose: Pose3D) -> np.ndarray:
    """3 x CROP_ROWS x CROP_COLS: the base's height above each cell, the cell's standard deviation,
    and whether it is known. Unknown cells hold 0, UNKNOWN_STD_M and 0."""
    out = np.zeros((3, CROP_ROWS * CROP_COLS), dtype=np.float32)
    out[1] = UNKNOWN_STD_M
    if grid is None or grid.height.size == 0:
        return out.reshape(3, CROP_ROWS, CROP_COLS)
    c, s = np.cos(pose.yaw), np.sin(pose.yaw)
    x = pose.x + c * _CROP[:, 0] - s * _CROP[:, 1]
    y = pose.y + s * _CROP[:, 0] + c * _CROP[:, 1]
    cols = np.floor((x - grid.origin_x) / grid.resolution).astype(int)
    rows = np.floor((y - grid.origin_y) / grid.resolution).astype(int)
    rows_n, cols_n = grid.height.shape
    inside = (rows >= 0) & (rows < rows_n) & (cols >= 0) & (cols < cols_n)
    heights = np.full(len(x), np.nan)
    variances = np.full(len(x), np.nan)
    heights[inside] = grid.height[rows[inside], cols[inside]]
    variances[inside] = grid.variance[rows[inside], cols[inside]]
    known = ~np.isnan(heights)
    out[0, known] = pose.z - heights[known]
    out[1, known] = np.minimum(np.sqrt(variances[known]), UNKNOWN_STD_M)
    out[2, known] = 1.0
    return out.reshape(3, CROP_ROWS, CROP_COLS)


def image_input(rgb: np.ndarray | None) -> np.ndarray:
    """3 x IMAGE_HEIGHT x IMAGE_WIDTH in [0, 1], resized from any frame. Zeros without one."""
    if rgb is None:
        return np.zeros((3, IMAGE_HEIGHT, IMAGE_WIDTH), dtype=np.float32)
    height, width = rgb.shape[:2]
    rows = ((np.arange(IMAGE_HEIGHT) + 0.5) * height / IMAGE_HEIGHT).astype(int)
    cols = ((np.arange(IMAGE_WIDTH) + 0.5) * width / IMAGE_WIDTH).astype(int)
    small = rgb[rows][:, cols]
    return np.ascontiguousarray(small.transpose(2, 0, 1), dtype=np.float32) / 255.0


def proprio_frame(
    gyro: np.ndarray,
    gravity: np.ndarray,
    q: np.ndarray,
    dq: np.ndarray,
    targets: np.ndarray,
    stand: np.ndarray,
) -> np.ndarray:
    """One step of the history, in the motors' order."""
    return np.concatenate([gyro, gravity, q - stand, dq, targets - stand]).astype(np.float32)


class ProprioHistory:
    """The last HISTORY_STEPS frames, oldest first. Starts filled with the first frame."""

    def __init__(self) -> None:
        self._frames: np.ndarray | None = None

    def reset(self) -> None:
        self._frames = None

    def add(self, frame: np.ndarray) -> None:
        if self._frames is None:
            self._frames = np.repeat(frame[None, :], HISTORY_STEPS, axis=0)
        else:
            self._frames = np.roll(self._frames, -1, axis=0)
            self._frames[-1] = frame

    def get(self) -> np.ndarray:
        """HISTORY_STEPS x PROPRIO_SIZE."""
        if self._frames is None:
            return np.zeros((HISTORY_STEPS, PROPRIO_SIZE), dtype=np.float32)
        return self._frames.copy()


class TerrainEncoder:
    """Runs the exported encoder. Call reset() when the robot starts walking."""

    def __init__(self, path: str | Path) -> None:
        import onnxruntime

        options = onnxruntime.SessionOptions()
        # One thread is plenty: a call takes about 1 ms.
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self._session = onnxruntime.InferenceSession(
            str(path), options, providers=["CPUExecutionProvider"]
        )
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((1, SCAN_POINTS, STATE_SIZE), dtype=np.float32)

    def __call__(
        self,
        elevation: np.ndarray,
        image: np.ndarray,
        proprio: np.ndarray,
        present: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Heights (m) and standard deviations (m) at each scan point, and class probabilities."""
        height, log_var, logits, self._state = self._session.run(
            None,
            {
                "elevation": elevation[None],
                "image": image[None],
                "proprio": proprio[None],
                "present": present[None].astype(np.float32),
                "state": self._state,
            },
        )
        probabilities = np.exp(logits[0] - logits[0].max(axis=-1, keepdims=True))
        probabilities /= probabilities.sum(axis=-1, keepdims=True)
        return height[0], np.exp(0.5 * log_var[0]), probabilities
