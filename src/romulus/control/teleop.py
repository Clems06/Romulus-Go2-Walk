"""Remote control of the Go2's walking policy, with the safety rules for the real robot.

This is the logic only, with no SDK, so that every rule is tested (tests/test_teleop.py). The DDS
side is robot/teleop.py.

The remote is the Go2's own, read from the `wireless_remote` bytes of rt/lowstate. Its buttons are
those of Unitree's Go2 deployment for mjlab policies (unitree_rl_mjlab/deploy/robots/go2):

- PASSIVE: damping only, the robot sinks slowly. L2 + Up: stand up.
- STAND: stiff, folded then to the policy's pose. R2 + A: walk. L2 + Down: lie down.
- WALK: the policy. L2 + Up: stand stiff. L2 + Down: lie down.
- LIE_DOWN: stiff, to the folded pose, then PASSIVE. L2 + Up: stand up.

L2 + B goes to PASSIVE from any mode, at once, for as long as both are held, and so does the body
tilting past MAX_TILT_RAD: the robot is falling, and stiff legs would only make it worse. Any other
fault lies the robot down (control/lie_down.py), as damping alone drops it on its belly: lost robot
state (then blind, from the last joint angles), a joint faster than its limit, a policy that fails
or outputs something that isn't 12 numbers, a flat battery. The program starts in PASSIVE and never
leaves it by itself. If the program itself stops, robot/guardian.py lies the robot down.

While walking, the sticks command the velocity only while L1 is held (a dead man's switch): left
stick forward and sideways, right stick turning. Released, or the remote silent, the command is zero
and the policy stands in place. The command also goes to zero while `hold_reason()` gives a reason:
the perception the policy relies on can't be trusted (robot/teleop.py).
"""

from __future__ import annotations

import math
import re
import struct
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from romulus.config import Limits
from romulus.control.lie_down import (
    DAMPING_KD,
    FOLDED,
    LIE_DOWN_SETTLE_S,
    STAND_KD,
    STAND_KP,
    Trajectory,
    lie_down,
)
from romulus.control.policy import gravity_in_body
from romulus.interfaces import VelocityCommand

NUM_MOTORS = 12

# The Go2's joint limits and speeds, from unitree_ros go2_description.urdf, in the motors' order
# (FR, FL, RR, RL; hip, thigh, calf).
_FRONT = ((-1.0472, 1.0472), (-1.5708, 3.4907), (-2.7227, -0.83776))
_REAR = ((-1.0472, 1.0472), (-0.5236, 4.5379), (-2.7227, -0.83776))
JOINT_LOWER = np.array([low for leg in (_FRONT, _FRONT, _REAR, _REAR) for low, _ in leg])
JOINT_UPPER = np.array([high for leg in (_FRONT, _FRONT, _REAR, _REAR) for _, high in leg])
JOINT_MAX_SPEED = np.array([30.1, 30.1, 15.7] * 4)
TARGET_MARGIN_RAD = 0.05
"""Targets stay this far inside the joint limits."""

STAND_UP_S = (1.0, 2.5)
"""From the current pose to FOLDED, then to the policy's standing pose."""
RESTAND_S = 1.5
"""From walking or lying down, straight to the standing pose."""

MAX_STATE_AGE_S = 0.1
MAX_TILT_RAD = 1.0
"""Unitree's limit for its Go2 deployment: past it, the robot is falling, so damp."""
MAX_STAND_TILT_RAD = 0.5
"""To stand up, the robot must be the right way up."""
STICK_DEADZONE = 0.1
MAX_ACCELERATION = np.array([1.0, 1.0, 2.0])
"""Of the command, in m/s², m/s² and rad/s², so that a stick pushed hard doesn't jerk the robot."""


class Mode(Enum):
    PASSIVE = "PASSIVE"
    STAND = "STAND"
    WALK = "WALK"
    LIE_DOWN = "LIE_DOWN"


# Bit i of wireless_remote[2] and [3], as in unitree_sdk2_python's example/wireless_controller.
_BUTTON_BITS = {
    2: ("R1", "L1", "Start", "Select", "R2", "L2", "F1", "F3"),
    3: ("A", "B", "X", "Y", "Up", "Right", "Down", "Left"),
}


@dataclass(frozen=True)
class Remote:
    """The Go2 remote's sticks, from -1 to 1 (right and forward positive), and held buttons."""

    lx: float = 0.0
    ly: float = 0.0
    rx: float = 0.0
    ry: float = 0.0
    buttons: frozenset[str] = frozenset()

    def held(self, *names: str) -> bool:
        return all(name in self.buttons for name in names)


def parse_remote(raw) -> Remote:
    """From LowState_.wireless_remote: 40 bytes, buttons in bytes 2 and 3, then little-endian floats
    lx at 4, rx at 8, ry at 12 and ly at 20."""
    data = bytes(int(value) & 0xFF for value in raw)
    if len(data) < 24:
        return Remote()
    buttons = frozenset(
        name
        for index, names in _BUTTON_BITS.items()
        for bit, name in enumerate(names)
        if data[index] >> bit & 1
    )
    lx, rx, ry = struct.unpack_from("<3f", data, 4)
    (ly,) = struct.unpack_from("<f", data, 20)
    sticks = [value if math.isfinite(value) else 0.0 for value in (lx, ly, rx, ry)]
    lx, ly, rx, ry = (max(-1.0, min(1.0, value)) for value in sticks)
    return Remote(lx, ly, rx, ry, buttons)


@dataclass
class Reading:
    """What the controller needs from one rt/lowstate message, motors in the SDK's order."""

    q: np.ndarray
    dq: np.ndarray
    gyro: np.ndarray
    quaternion: np.ndarray
    """w, x, y, z, as the IMU gives it."""
    age_s: float
    """Since the message arrived."""
    battery_pct: float | None = None
    """None where there is no battery to read, as in the simulator."""
    tau: np.ndarray | None = None
    """The motors' estimated torques."""


@dataclass
class MotorTargets:
    q: np.ndarray
    kp: np.ndarray
    kd: np.ndarray


@dataclass(frozen=True)
class BatterySettings:
    min_to_stand_pct: float = 20.0
    lie_down_below_pct: float = 10.0


def tilt(quaternion: np.ndarray) -> float:
    """The angle between the body's vertical and the world's, in radians."""
    gravity = gravity_in_body(np.asarray(quaternion, dtype=np.float64))
    return float(math.acos(max(-1.0, min(1.0, -gravity[2]))))


def _deadzone(value: float) -> float:
    if abs(value) < STICK_DEADZONE:
        return 0.0
    return math.copysign((abs(value) - STICK_DEADZONE) / (1.0 - STICK_DEADZONE), value)


def stick_command(remote: Remote, limits: Limits) -> VelocityCommand:
    """The velocity the sticks ask for, within the limits, or zero unless L1 is held."""
    if not remote.held("L1"):
        return VelocityCommand()
    return VelocityCommand(
        vx=_deadzone(remote.ly) * limits.max_vx,
        vy=-_deadzone(remote.lx) * limits.max_vy,
        wz=-_deadzone(remote.rx) * limits.max_wz,
    )


@dataclass
class TeleopController:
    """Call update() at a steady rate, faster than the walker's, and send what it returns.

    `walker` has `stand`, `kp`, `kd`, `rate_hz`, reset() and step(gyro, quaternion, q, dq,
    command), in the motors' order. `hold_reason()` gives why the walker can't be trusted to move
    now, or None: walking can't start, and the command stays zero, while it gives one.
    """

    walker: object
    limits: Limits
    hold_reason: Callable[[], str | None] = lambda: None
    battery: BatterySettings | None = field(default_factory=BatterySettings)
    """None to skip the battery checks, as in simulation."""
    events: list[str] = field(default_factory=list)
    """What happened, for the operator: the caller prints and clears it."""

    def __post_init__(self) -> None:
        self.mode = Mode.PASSIVE
        self.command = VelocityCommand()
        """The command the walker last got, after limits, the dead man's switch and ramping."""
        self.holding: str | None = None
        """Why the command is held at zero, while walking."""
        self.has_stood = False
        """Whether the robot has finished standing up once: from then on, the perception is
        upright and on the ground."""
        self._entered_at = 0.0
        self._trajectory: Trajectory | None = None
        self._last_q = np.array(self.walker.stand, dtype=np.float64)
        self._targets = self._last_q.copy()
        self._previous_buttons: frozenset[str] = frozenset()
        self._next_step_at = 0.0

    # Transitions

    def _enter(self, mode: Mode, now: float, why: str) -> None:
        self.events.append(f"{self.mode.value} -> {mode.value}: {why}")
        self.mode, self._entered_at = mode, now
        self.command, self.holding = VelocityCommand(), None

    def damp(self, now: float, why: str) -> None:
        """Damping only, at once: the robot sinks to the ground slowly."""
        if self.mode is not Mode.PASSIVE:
            self._enter(Mode.PASSIVE, now, why)

    def _stand(self, now: float, reading: Reading) -> None:
        angle = tilt(reading.quaternion)
        if angle > MAX_STAND_TILT_RAD:
            self.events.append(f"Won't stand: tilted {math.degrees(angle):.0f} degrees")
            return
        if self.battery and reading.battery_pct is not None:
            if reading.battery_pct < self.battery.min_to_stand_pct:
                self.events.append(f"Won't stand: battery at {reading.battery_pct:.0f}%")
                return
        stand = np.asarray(self.walker.stand, dtype=np.float64)
        start = np.asarray(reading.q, dtype=np.float64)
        if self.mode is Mode.PASSIVE:
            first, second = STAND_UP_S
            self._trajectory = Trajectory([0.0, first, second], [start, FOLDED, stand])
        else:
            self._trajectory = Trajectory([0.0, RESTAND_S], [start, stand])
        self._enter(Mode.STAND, now, "stand up")

    def _walk(self, now: float) -> None:
        if self.mode is not Mode.STAND or now - self._entered_at < self._trajectory.duration:
            self.events.append("Won't walk: not standing yet")
            return
        reason = self.hold_reason()
        if reason is not None:
            self.events.append(f"Won't walk: {reason}")
            return
        self.walker.reset()
        self._next_step_at = now
        self._enter(Mode.WALK, now, "walk")

    def lie_down(self, now: float, why: str) -> None:
        """Fold the legs under the body, stiff, then damp. From the last joint angles read."""
        if self.mode not in (Mode.STAND, Mode.WALK):
            return
        stand = self.walker.stand if self.mode is Mode.WALK else None
        self._trajectory = lie_down(self._last_q, stand)
        self._enter(Mode.LIE_DOWN, now, why)

    def _fault(self, now: float, why: str) -> None:
        """Lie down if up, else damp."""
        if self.mode in (Mode.STAND, Mode.WALK):
            self.lie_down(now, f"FAULT: {why}")
        elif self.mode is not Mode.LIE_DOWN:
            self.damp(now, f"FAULT: {why}")

    # The loop

    def update(self, now: float, reading: Reading | None, remote: Remote) -> MotorTargets:
        """Joint targets and gains for now, on the time.monotonic() clock."""
        if reading is None or reading.age_s > MAX_STATE_AGE_S:
            # Blind: lie down from the last joint angles read, on time alone.
            age = "none" if reading is None else f"{reading.age_s:.2f} s old"
            self._fault(now, f"no fresh robot state ({age})")
            return self._trajectory_step(now)
        self._last_q = np.asarray(reading.q, dtype=np.float64)

        pressed = remote.buttons - self._previous_buttons
        self._previous_buttons = remote.buttons
        if remote.held("L2", "B"):
            self.damp(now, "L2 + B")
            return self._damping()
        self._check(now, reading)
        if "L2" in remote.buttons:
            if "Up" in pressed and self.mode is not Mode.STAND:
                self._stand(now, reading)
            elif "Down" in pressed and self.mode in (Mode.STAND, Mode.WALK):
                self.lie_down(now, "lie down")
        if remote.held("R2") and "A" in pressed:
            self._walk(now)

        if self.mode is Mode.WALK:
            return self._walk_step(now, reading, remote)
        return self._trajectory_step(now)

    def _trajectory_step(self, now: float) -> MotorTargets:
        """Damping, or the stiff trajectory of standing up or lying down."""
        if self.mode is Mode.PASSIVE:
            return self._damping()
        elapsed = now - self._entered_at
        if self.mode is Mode.LIE_DOWN and elapsed >= self._trajectory.duration + LIE_DOWN_SETTLE_S:
            self.damp(now, "lying down")
            return self._damping()
        if self.mode is Mode.STAND and elapsed >= self._trajectory.duration:
            self.has_stood = True
        self._targets = self._trajectory.at(elapsed)
        return MotorTargets(_clip(self._targets), STAND_KP.copy(), STAND_KD.copy())

    def _check(self, now: float, reading: Reading) -> None:
        if self.mode is Mode.PASSIVE:
            return
        angle = tilt(reading.quaternion)
        if angle > MAX_TILT_RAD:
            self.damp(now, f"FAULT: tilted {math.degrees(angle):.0f} degrees")
            return
        if self.mode is Mode.WALK:
            speed = np.abs(np.asarray(reading.dq))
            too_fast = np.flatnonzero(speed > JOINT_MAX_SPEED)
            if too_fast.size:
                joint = int(too_fast[0])
                self._fault(now, f"motor {joint} at {speed[joint]:.1f} rad/s")
                return
            if self.battery and reading.battery_pct is not None:
                if reading.battery_pct < self.battery.lie_down_below_pct:
                    self.lie_down(now, f"battery at {reading.battery_pct:.0f}%")

    def _walk_step(self, now: float, reading: Reading, remote: Remote) -> MotorTargets:
        if now >= self._next_step_at:
            dt = 1.0 / self.walker.rate_hz
            # Late by more than a step: start the schedule over rather than catch up in a burst.
            self._next_step_at = max(self._next_step_at + dt, now)
            wanted = stick_command(remote, self.limits)
            reason = self.hold_reason()
            if _kind(reason) != _kind(self.holding):
                self.events.append(f"Holding still: {reason}" if reason else "Moving again")
            self.holding = reason
            if reason is not None:
                wanted = VelocityCommand()
            self.command = _ramp(self.command, wanted, dt)
            try:
                targets = np.asarray(
                    self.walker.step(
                        reading.gyro, reading.quaternion, reading.q, reading.dq, self.command
                    ),
                    dtype=np.float64,
                )
            except Exception as error:  # noqa: BLE001 (any failure of the policy lies down)
                self._fault(now, f"the walker failed: {error!r}")
                return self._trajectory_step(now)
            if targets.shape != (NUM_MOTORS,) or not np.all(np.isfinite(targets)):
                self._fault(now, "the policy's output isn't 12 numbers")
                return self._trajectory_step(now)
            self._targets = targets
        kp = np.asarray(self.walker.kp, dtype=np.float64)
        kd = np.asarray(self.walker.kd, dtype=np.float64)
        return MotorTargets(_clip(self._targets), kp.copy(), kd.copy())

    def _damping(self) -> MotorTargets:
        return MotorTargets(
            self._last_q.copy(), np.zeros(NUM_MOTORS), np.full(NUM_MOTORS, DAMPING_KD)
        )


def _kind(reason: str | None) -> str | None:
    """A reason without its numbers, which change at every step."""
    return None if reason is None else re.sub(r"[-+]?\d[\d.]*", "#", reason)


def _clip(targets: np.ndarray) -> np.ndarray:
    return np.clip(targets, JOINT_LOWER + TARGET_MARGIN_RAD, JOINT_UPPER - TARGET_MARGIN_RAD)


def _ramp(current: VelocityCommand, wanted: VelocityCommand, dt: float) -> VelocityCommand:
    now = np.array([current.vx, current.vy, current.wz])
    goal = np.array([wanted.vx, wanted.vy, wanted.wz])
    step = np.clip(goal - now, -MAX_ACCELERATION * dt, MAX_ACCELERATION * dt)
    vx, vy, wz = (float(value) for value in now + step)
    return VelocityCommand(vx=vx, vy=vy, wz=wz)
