"""The remote and the safety rules of the walking policy on the real robot (control/teleop.py)."""

import struct

import numpy as np
import pytest
from numpy.testing import assert_allclose

from romulus.config import Limits
from romulus.control.lie_down import (
    DAMPING_KD,
    FOLDED,
    LIE_DOWN_S,
    LIE_DOWN_SETTLE_S,
    STAND_KP,
    TO_STAND_S,
)
from romulus.control.teleop import (
    JOINT_LOWER,
    JOINT_UPPER,
    STAND_UP_S,
    BatterySettings,
    Mode,
    Reading,
    Remote,
    TeleopController,
    parse_remote,
    stick_command,
)

STAND = np.array([-0.1, 0.9, -1.8, 0.1, 0.9, -1.8, -0.1, 0.9, -1.8, 0.1, 0.9, -1.8])
LYING = np.array([0.0, 1.3, -2.6] * 4)
LEVEL = np.array([1.0, 0.0, 0.0, 0.0])
LIMITS = Limits(max_vx=0.3, max_vy=0.2, max_wz=0.4)
DT = 0.005


class FakeWalker:
    stand = STAND
    kp = np.full(12, 20.0)
    kd = np.full(12, 1.0)
    rate_hz = 50.0

    def __init__(self):
        self.commands, self.resets = [], 0
        self.output = STAND + 0.01

    def reset(self):
        self.resets += 1

    def step(self, gyro, quaternion, q, dq, command):
        self.commands.append(command)
        return self.output


def reading(q=LYING, quaternion=LEVEL, age=0.0, battery=None, dq=None):
    return Reading(
        q=np.array(q, dtype=float),
        dq=np.zeros(12) if dq is None else np.array(dq, dtype=float),
        gyro=np.zeros(3),
        quaternion=np.array(quaternion, dtype=float),
        age_s=age,
        battery_pct=battery,
    )


def tilted(angle):
    return np.array([np.cos(angle / 2), np.sin(angle / 2), 0.0, 0.0])


class Driver:
    """Steps a controller at 200 Hz, as robot/teleop.py does."""

    def __init__(self, hold=lambda: None, battery=None):
        self.walker = FakeWalker()
        self.controller = TeleopController(self.walker, LIMITS, hold_reason=hold, battery=battery)
        self.now = 0.0
        self.last = None

    def run(self, seconds, remote=None, state=None):
        remote = remote or Remote()
        state = state or reading()
        for _ in range(max(1, round(seconds / DT))):
            self.last = self.controller.update(self.now, state, remote)
            self.now += DT
        return self.last

    def press(self, *buttons, state=None):
        """Hold the first buttons, then press the last one, then let go of all."""
        held = frozenset(buttons[:-1])
        self.run(DT, Remote(buttons=held), state)
        self.run(DT, Remote(buttons=held | {buttons[-1]}), state)
        return self.run(DT, Remote(), state)

    @property
    def mode(self):
        return self.controller.mode

    def stand_up(self):
        self.press("L2", "Up")
        assert self.mode is Mode.STAND
        self.run(STAND_UP_S[-1] + 0.1, state=reading(STAND))

    def walk(self):
        self.stand_up()
        self.press("R2", "A", state=reading(STAND))
        assert self.mode is Mode.WALK


def remote_bytes(buttons2=0, buttons3=0, lx=0.0, ly=0.0, rx=0.0, ry=0.0):
    """As unitree_mujoco's bridge packs them (unitree_sdk2py_bridge.py)."""
    data = bytearray(40)
    data[2], data[3] = buttons2, buttons3
    data[4:8], data[8:12], data[12:16] = (struct.pack("f", value) for value in (lx, rx, ry))
    data[20:24] = struct.pack("f", ly)
    return list(data)


# The remote


def test_remote_buttons_and_sticks_as_the_simulator_packs_them():
    # The bridge: int("00" + LT RT SELECT START LB RB, 2) and int(left down right up Y X B A, 2).
    remote = parse_remote(remote_bytes(0b00100010, 0b00010001, lx=0.5, ly=-0.25, rx=1.0, ry=-1.0))
    assert remote.buttons == {"L2", "L1", "Up", "A"}
    assert (remote.lx, remote.ly, remote.rx, remote.ry) == (0.5, -0.25, 1.0, -1.0)
    assert parse_remote(remote_bytes(0b00010001, 0b11000010)).buttons == {
        "R2",
        "R1",
        "Left",
        "Down",
        "B",
    }


def test_remote_garbage_is_harmless():
    assert parse_remote([]) == Remote()
    remote = parse_remote(remote_bytes(lx=float("nan"), ly=7.0))
    assert (remote.lx, remote.ly) == (0.0, 1.0)


def test_sticks_drive_only_while_l1_is_held():
    assert stick_command(Remote(ly=1.0, lx=1.0, rx=1.0), LIMITS) == stick_command(Remote(), LIMITS)
    command = stick_command(Remote(ly=1.0, lx=1.0, rx=-1.0, buttons=frozenset({"L1"})), LIMITS)
    assert (command.vx, command.vy, command.wz) == pytest.approx((0.3, -0.2, 0.4))
    small = stick_command(Remote(ly=0.05, buttons=frozenset({"L1"})), LIMITS)
    assert small.vx == 0.0


# Starting and standing


def test_starts_damping_and_stays_there_by_itself():
    driver = Driver()
    targets = driver.run(5.0, Remote(ly=1.0, buttons=frozenset({"L1"})))
    assert driver.mode is Mode.PASSIVE
    assert_allclose(targets.kp, 0.0)
    assert_allclose(targets.kd, DAMPING_KD)
    assert_allclose(targets.q, LYING)
    assert driver.walker.commands == []


def test_stands_up_through_the_folded_pose_to_the_policys():
    driver = Driver()
    driver.press("L2", "Up")
    assert driver.mode is Mode.STAND
    folded = driver.run(STAND_UP_S[0] - 2 * DT)
    assert_allclose(folded.q, FOLDED, atol=0.02)
    assert np.all(folded.kp > 0)
    standing = driver.run(STAND_UP_S[1])
    assert_allclose(standing.q, STAND)


def test_up_alone_or_before_l2_does_nothing():
    driver = Driver()
    driver.press("Up")
    driver.press("Up", "L2")
    assert driver.mode is Mode.PASSIVE


def test_wont_stand_upside_down_or_on_a_flat_battery():
    driver = Driver(battery=BatterySettings())
    driver.press("L2", "Up", state=reading(quaternion=tilted(1.0), battery=80))
    assert driver.mode is Mode.PASSIVE
    driver.press("L2", "Up", state=reading(battery=15))
    assert driver.mode is Mode.PASSIVE
    driver.press("L2", "Up", state=reading(battery=80))
    assert driver.mode is Mode.STAND


# Walking


def test_walks_only_once_standing():
    driver = Driver()
    driver.press("L2", "Up")
    driver.press("R2", "A")
    assert driver.mode is Mode.STAND
    driver.run(STAND_UP_S[-1])
    driver.press("R2", "A")
    assert driver.mode is Mode.WALK
    assert driver.walker.resets == 1


def test_walking_steps_the_policy_at_its_rate_with_its_gains():
    driver = Driver()
    driver.walk()
    steps = len(driver.walker.commands)
    targets = driver.run(1.0, state=reading(STAND))
    assert len(driver.walker.commands) - steps == pytest.approx(50, abs=1)
    assert_allclose(targets.q, driver.walker.output)
    assert_allclose(targets.kp, 20.0)


def test_command_ramps_up_and_stops_when_l1_is_released():
    driver = Driver()
    driver.walk()
    driver.run(0.1, Remote(ly=1.0, buttons=frozenset({"L1"})), reading(STAND))
    assert 0.0 < driver.controller.command.vx < 0.3
    driver.run(1.0, Remote(ly=1.0, buttons=frozenset({"L1"})), reading(STAND))
    assert driver.controller.command.vx == pytest.approx(0.3)
    driver.run(1.0, Remote(ly=1.0), reading(STAND))
    assert driver.controller.command.vx == pytest.approx(0.0)


def test_perception_holds_the_robot_still_and_blocks_walking():
    reason = ["no LiDAR scan yet"]
    driver = Driver(hold=lambda: reason[0])
    driver.stand_up()
    driver.press("R2", "A", state=reading(STAND))
    assert driver.mode is Mode.STAND
    reason[0] = None
    driver.press("R2", "A", state=reading(STAND))
    assert driver.mode is Mode.WALK
    reason[0] = "the LiDAR is silent for 0.6 s"
    driver.run(1.0, Remote(ly=1.0, buttons=frozenset({"L1"})), reading(STAND))
    assert driver.mode is Mode.WALK
    assert driver.controller.command.vx == 0.0
    assert driver.controller.holding == reason[0]
    reason[0] = "the LiDAR is silent for 1.6 s"
    driver.controller.events.clear()
    driver.run(1.0, state=reading(STAND))
    assert driver.controller.events == []  # said once, not at every step
    assert driver.controller.holding == reason[0]


def test_lies_down_from_walking_through_the_standing_pose_then_damps():
    driver = Driver()
    driver.walk()
    stepping = STAND.copy()
    stepping[1] += 0.4  # a leg in the air
    driver.press("L2", "Down", state=reading(stepping))
    assert driver.mode is Mode.LIE_DOWN
    standing = driver.run(TO_STAND_S - 2 * DT, state=reading(stepping))
    assert_allclose(standing.q, STAND, atol=0.02)
    assert_allclose(standing.kp, STAND_KP)
    folded = driver.run(LIE_DOWN_S, state=reading(STAND))
    assert_allclose(folded.q, FOLDED, atol=0.02)
    driver.run(LIE_DOWN_SETTLE_S + 0.1, state=reading(FOLDED))
    assert driver.mode is Mode.PASSIVE


def test_lies_down_from_standing_straight_to_folded():
    driver = Driver()
    driver.stand_up()
    driver.press("L2", "Down", state=reading(STAND))
    targets = driver.run(LIE_DOWN_S - 2 * DT, state=reading(STAND))
    assert_allclose(targets.q, FOLDED, atol=0.02)


# Faults: a fall and L2 + B damp; anything else lies the robot down


@pytest.mark.parametrize("start", ["stand", "walk"])
def test_l2_b_damps_at_once_from_anywhere(start):
    driver = Driver()
    driver.stand_up() if start == "stand" else driver.walk()
    targets = driver.run(DT, Remote(buttons=frozenset({"L2", "B"})), reading(STAND))
    assert driver.mode is Mode.PASSIVE
    assert_allclose(targets.kp, 0.0)


def test_l2_b_wins_over_standing_up():
    driver = Driver()
    driver.run(DT, Remote(buttons=frozenset({"L2", "B", "Up"})))
    assert driver.mode is Mode.PASSIVE


def lies_down(driver, state):
    """Whether the robot lies down within a policy step: stiff to FOLDED, then damping."""
    for _ in range(round(0.02 / DT) + 1):
        targets = driver.run(DT, state=state)
        if driver.mode is Mode.LIE_DOWN:
            break
    if driver.mode is not Mode.LIE_DOWN or not np.all(targets.kp > 0):
        return False
    folded = driver.run(TO_STAND_S + LIE_DOWN_S, state=state)
    if not np.allclose(folded.q, FOLDED, atol=0.02):
        return False
    driver.run(LIE_DOWN_SETTLE_S + 0.1, state=state)
    return driver.mode is Mode.PASSIVE


def test_stale_state_lies_down_blind():
    driver = Driver()
    driver.walk()
    assert lies_down(driver, reading(STAND, age=0.2))


def test_missing_state_lies_down_blind():
    driver = Driver()
    driver.stand_up()
    targets = driver.controller.update(driver.now, None, Remote())
    assert driver.mode is Mode.LIE_DOWN
    assert np.all(targets.kp > 0)
    driver.now += LIE_DOWN_S
    targets = driver.controller.update(driver.now, None, Remote())
    assert_allclose(targets.q, FOLDED)


def test_stale_state_while_lying_damps_as_before():
    driver = Driver()
    targets = driver.controller.update(0.0, None, Remote())
    assert driver.mode is Mode.PASSIVE
    assert_allclose(targets.kp, 0.0)


def test_falling_over_damps():
    driver = Driver()
    driver.walk()
    driver.run(DT, state=reading(STAND, quaternion=tilted(0.9)))
    assert driver.mode is Mode.WALK
    driver.run(DT, state=reading(STAND, quaternion=tilted(1.1)))
    assert driver.mode is Mode.PASSIVE


def test_a_joint_too_fast_lies_down():
    driver = Driver()
    driver.walk()
    dq = np.zeros(12)
    dq[2] = 20.0  # a calf, limited to 15.7 rad/s
    driver.run(DT, state=reading(STAND, dq=dq))
    assert driver.mode is Mode.LIE_DOWN


@pytest.mark.parametrize("output", [np.full(12, np.nan), np.zeros(5)])
def test_a_bad_policy_output_lies_down(output):
    driver = Driver()
    driver.walk()
    driver.walker.output = output
    assert lies_down(driver, reading(STAND))


def test_a_failing_walker_lies_down():
    driver = Driver()
    driver.walk()

    def fail(*_args):
        raise RuntimeError("onnx")

    driver.walker.step = fail
    assert lies_down(driver, reading(STAND))


def test_low_battery_lies_down():
    driver = Driver(battery=BatterySettings())
    driver.press("L2", "Up", state=reading(battery=50))
    driver.run(STAND_UP_S[-1] + 0.1, state=reading(STAND, battery=50))
    driver.press("R2", "A", state=reading(STAND, battery=50))
    assert driver.mode is Mode.WALK
    driver.run(DT, state=reading(STAND, battery=9))
    assert driver.mode is Mode.LIE_DOWN


def test_targets_stay_inside_the_joint_limits():
    driver = Driver()
    driver.walk()
    driver.walker.output = np.full(12, 10.0)
    targets = driver.run(0.05, state=reading(STAND))
    assert np.all(targets.q < JOINT_UPPER)
    driver.walker.output = np.full(12, -10.0)
    targets = driver.run(0.05, state=reading(STAND))
    assert np.all(targets.q > JOINT_LOWER)
