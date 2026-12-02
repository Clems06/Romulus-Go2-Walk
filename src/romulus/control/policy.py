"""Run a walking policy trained with our mjlab tasks (learning/locomotion/tasks.py), from ONNX.

Everything that differs between policies comes from the file's metadata: which inputs it takes and
in what order, its joint order, gains, default pose and action scale. So the blind policy, the
teacher and the student all run through this class.

What isn't in the metadata, and must match learning/locomotion/tasks.py and unitree_rl_mjlab:
POLICY_DT, PHASE_PERIOD_S, COMMAND_RANGES, HEIGHT_SCAN_SCALE.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime

from romulus.geometry import SCAN_COLS, SCAN_ROWS
from romulus.interfaces import VelocityCommand
from romulus.robot import go2

POLICY_DT = 0.02  # decimation 4 x timestep 0.005
PHASE_PERIOD_S = 0.6
STANDING_COMMAND = 0.1  # below this speed, the phase input is zero
# vx, vy, wz: the ranges the policies were trained on (learning/locomotion/tasks.py)
COMMAND_RANGES = ((-0.5, 1.0), (-0.5, 0.5), (-1.0, 1.0))
HEIGHT_SCAN_SCALE = 1 / 5.0  # 1 / the scan's max_distance
SCAN_SIZE = SCAN_ROWS * SCAN_COLS

SUPPORTED_INPUTS = {
    "base_ang_vel",
    "projected_gravity",
    "command",
    "phase",
    "joint_pos",
    "joint_vel",
    "actions",
    "height_scan",
    # The student's (learning/encoder/distill.py): the encoder's outputs at each scan point.
    "height_std",
    "terrain_class",
}


def gravity_in_body(quaternion: np.ndarray) -> np.ndarray:
    """Gravity's direction in the base's frame, from its w, x, y, z orientation."""
    w, x, y, z = quaternion
    return np.array(
        [2 * (w * y - x * z), -2 * (w * x + y * z), 1 - 2 * (w * w + z * z)], dtype=np.float32
    )


def _floats(text: str) -> np.ndarray:
    return np.array([float(value) for value in text.split(",")], dtype=np.float32)


class MjlabPolicy:
    """Call step() every POLICY_DT seconds, and send its targets with `kp` and `kd`.

    Arguments and results use the motors' order (go2.MOTOR_JOINTS).
    """

    def __init__(self, path: str | Path) -> None:
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 1
        self._session = onnxruntime.InferenceSession(
            str(path), options, providers=["CPUExecutionProvider"]
        )
        meta = self._session.get_modelmeta().custom_metadata_map
        self.inputs = meta["observation_names"].split(",")
        unknown = set(self.inputs) - SUPPORTED_INPUTS
        if unknown:
            raise ValueError(f"{path} takes inputs this runner doesn't know: {sorted(unknown)}")
        self.needs_height_scan = "height_scan" in self.inputs
        self.needs_terrain = "height_std" in self.inputs or "terrain_class" in self.inputs

        names = meta["joint_names"].split(",")
        # Policy joint i drives motor _to_motor[i].
        self._to_motor = np.array([go2.MOTOR_JOINTS.index(name) for name in names])
        self._default = _floats(meta["default_joint_pos"])
        scale = _floats(meta["action_scale"])
        self._scale = np.broadcast_to(scale, self._default.shape).astype(np.float32)

        self.kp = np.empty(len(names), dtype=np.float32)
        self.kd = np.empty(len(names), dtype=np.float32)
        self.stand = np.empty(len(names), dtype=np.float32)
        self.kp[self._to_motor] = _floats(meta["joint_stiffness"])
        self.kd[self._to_motor] = _floats(meta["joint_damping"])
        self.stand[self._to_motor] = self._default
        self.rate_hz = 1.0 / POLICY_DT
        self.reset()

    def reset(self) -> None:
        """Start over, as at the start of a training episode."""
        self._action = np.zeros_like(self._default)
        self._steps = 0

    def observation(
        self,
        gyro: np.ndarray,
        quaternion: np.ndarray,
        q: np.ndarray,
        dq: np.ndarray,
        command: VelocityCommand,
        height_scan: np.ndarray | None = None,
        height_std: np.ndarray | None = None,
        terrain_class: np.ndarray | None = None,
    ) -> np.ndarray:
        """The policy's inputs, in the order of its metadata.

        `height_scan` is the base's height above the ground at each scan point, in metres, in the
        order of geometry.scan_offsets(). The student also takes the encoder's standard deviation
        there, in metres, and its class probabilities, SCAN_SIZE x classes.
        """
        velocity = np.array([command.vx, command.vy, command.wz], dtype=np.float32)
        velocity = np.clip(velocity, *np.array(COMMAND_RANGES, dtype=np.float32).T)
        phase = np.zeros(2, dtype=np.float32)
        if np.linalg.norm(velocity) >= STANDING_COMMAND:
            angle = 2 * np.pi * ((self._steps * POLICY_DT) % PHASE_PERIOD_S) / PHASE_PERIOD_S
            phase[:] = np.sin(angle), np.cos(angle)

        terms = {
            "base_ang_vel": np.asarray(gyro, dtype=np.float32),
            "projected_gravity": gravity_in_body(quaternion),
            "command": velocity,
            "phase": phase,
            "joint_pos": np.asarray(q, dtype=np.float32)[self._to_motor] - self._default,
            "joint_vel": np.asarray(dq, dtype=np.float32)[self._to_motor],
            "actions": self._action,
        }
        if self.needs_height_scan:
            if height_scan is None or len(height_scan) != SCAN_SIZE:
                raise ValueError(f"This policy needs a height scan of {SCAN_SIZE} values")
            terms["height_scan"] = np.asarray(height_scan, dtype=np.float32) * HEIGHT_SCAN_SCALE
        if self.needs_terrain:
            if height_std is None or terrain_class is None:
                raise ValueError("This policy needs the encoder's outputs")
            terms["height_std"] = np.asarray(height_std, dtype=np.float32) * HEIGHT_SCAN_SCALE
            terms["terrain_class"] = np.asarray(terrain_class, dtype=np.float32).ravel()
        return np.concatenate([terms[name] for name in self.inputs])

    def step(
        self,
        gyro: np.ndarray,
        quaternion: np.ndarray,
        q: np.ndarray,
        dq: np.ndarray,
        command: VelocityCommand,
        height_scan: np.ndarray | None = None,
        height_std: np.ndarray | None = None,
        terrain_class: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return the 12 joint targets. The quaternion is w, x, y, z, as the IMU gives it."""
        inputs = self.observation(
            gyro, quaternion, q, dq, command, height_scan, height_std, terrain_class
        )
        return self.act(inputs)

    def act(self, inputs: np.ndarray) -> np.ndarray:
        """Run the network on inputs built elsewhere, as in distillation, and return the targets."""
        self._action = self._session.run(None, {"obs": inputs[None, :].astype(np.float32)})[0][0]
        self._steps += 1
        return self.targets(self._action)

    def advance(self, action: np.ndarray) -> None:
        """Count a step that another policy took, as in distillation."""
        self.last_action = action
        self._steps += 1

    def targets(self, action: np.ndarray) -> np.ndarray:
        """Joint targets in the motors' order, from an action in the policy's joint order."""
        targets = np.empty_like(self._default)
        targets[self._to_motor] = action * self._scale + self._default
        return targets

    @property
    def last_action(self) -> np.ndarray:
        """The last action, in the policy's joint order: its next input."""
        return self._action

    @last_action.setter
    def last_action(self, action: np.ndarray) -> None:
        """For when another policy acted, as in distillation."""
        self._action = np.asarray(action, dtype=np.float32)
