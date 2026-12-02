"""The Go2's geometry that the stack needs, from unitree_ros go2_description.urdf.

The simulator mounts its sensors from these values, so the two can't disagree.
"""

from __future__ import annotations

import numpy as np

# The URDF's "radar" link on base_link: tilted by 165°, so that the dome looks down and forward.
LIDAR_POSITION = (0.28945, 0.0, -0.046825)
LIDAR_PITCH_RAD = 2.8782
CAMERA_POSITION = (0.32715, -0.00003, 0.04297)
# The IMU, in unitree_mujoco's go2.xml. The simulator reports this point's position as the robot's.
IMU_POSITION = (-0.02557, 0.0, 0.04232)

# Everything within this box around the base, in its frame, is the robot itself: body and legs,
# with some margin for the legs' swing. The ground below it is hidden anyway.
BODY_HALF_LENGTH_M = 0.42
BODY_HALF_WIDTH_M = 0.22


def lidar_rotation() -> np.ndarray:
    """From the LiDAR's frame to the base's."""
    c, s = np.cos(LIDAR_PITCH_RAD), np.sin(LIDAR_PITCH_RAD)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def lidar_to_base(points: np.ndarray) -> np.ndarray:
    """Move Nx3 LiDAR points into the base's frame, without the hits on the robot itself."""
    in_base = points @ lidar_rotation().T + np.array(LIDAR_POSITION)
    on_robot = (np.abs(in_base[:, 0]) < BODY_HALF_LENGTH_M) & (
        np.abs(in_base[:, 1]) < BODY_HALF_WIDTH_M
    )
    return in_base[~on_robot]


# The motors' order in the SDK's messages: front right, front left, rear right, rear left.
MOTOR_JOINTS = tuple(
    f"{leg}_{part}_joint" for leg in ("FR", "FL", "RR", "RL") for part in ("hip", "thigh", "calf")
)
