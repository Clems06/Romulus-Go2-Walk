"""The guardian's decisions: when to take over, and how to lie the robot down."""

import numpy as np
import pytest

from romulus.control.lie_down import FOLDED, LIE_DOWN_S, TO_STAND_S
from romulus.robot.guardian import TAKEOVER, Watch, takeover_plan

STAND = np.array([0.0, 0.9, -1.8] * 4)
WALKING_Q = STAND + np.array([0.1, 0.3, -0.4] * 4)


def test_waits_quietly_before_the_first_mode():
    watch = Watch(timeout_s=0.1)
    watch.check(100.0)
    assert watch.verdict is None


def test_ignores_a_closed_pipe_before_any_mode():
    watch = Watch()
    watch.feed(0.0, b"")
    assert watch.verdict is not None and watch.mode is None  # main() then exits doing nothing


def test_reports_keep_it_quiet():
    watch = Watch(timeout_s=0.1)
    for tick in range(100):
        watch.feed(tick * 0.005, b"WALK\n")
        watch.check(tick * 0.005)
    assert watch.verdict is None and watch.mode == "WALK"


def test_silence_is_a_hang():
    watch = Watch(timeout_s=0.1)
    watch.feed(1.0, b"STAND\n")
    watch.check(1.09)
    assert watch.verdict is None
    watch.check(1.11)
    assert watch.verdict is not None and watch.hung and watch.mode == "STAND"


def test_closed_pipe_is_an_end_not_a_hang():
    watch = Watch()
    watch.feed(0.0, b"WALK\n")
    watch.feed(0.01, b"")
    assert watch.verdict is not None and not watch.hung and watch.mode == "WALK"


def test_takeover_message():
    watch = Watch()
    watch.feed(0.0, f"WALK\n{TAKEOVER}\n".encode())
    assert watch.verdict is not None and not watch.hung and watch.mode == "WALK"


def test_messages_split_across_reads():
    watch = Watch()
    watch.feed(0.0, b"WA")
    assert watch.mode is None
    watch.feed(0.001, b"LK\nLIE_")
    assert watch.mode == "WALK"
    watch.feed(0.002, b"DOWN\n")
    assert watch.mode == "LIE_DOWN"


def test_garbage_is_ignored():
    watch = Watch()
    watch.feed(0.0, b"\xff\xfenonsense\nSTAND\n")
    assert watch.mode == "STAND" and watch.verdict is None


def test_walking_goes_through_the_stand_pose():
    plan = takeover_plan("WALK", WALKING_Q, STAND)
    assert plan.duration == pytest.approx(TO_STAND_S + LIE_DOWN_S)
    np.testing.assert_allclose(plan.at(0.0), WALKING_Q)
    np.testing.assert_allclose(plan.at(TO_STAND_S), STAND)
    np.testing.assert_allclose(plan.at(plan.duration), FOLDED)


@pytest.mark.parametrize("mode", ["STAND", "LIE_DOWN"])
def test_standing_folds_straight(mode):
    plan = takeover_plan(mode, STAND, STAND)
    assert plan.duration == pytest.approx(LIE_DOWN_S)
    np.testing.assert_allclose(plan.at(0.0), STAND)
    np.testing.assert_allclose(plan.at(LIE_DOWN_S), FOLDED)


def test_plan_moves_smoothly():
    plan = takeover_plan("WALK", WALKING_Q, STAND)
    times = np.arange(0.0, plan.duration, 0.005)
    steps = np.diff([plan.at(t) for t in times], axis=0)
    assert np.abs(steps).max() < 0.02  # radians per 5 ms tick: below 4 rad/s


def test_damping_only_when_passive_or_blind():
    assert takeover_plan("PASSIVE", STAND, STAND) is None
    assert takeover_plan(None, STAND, STAND) is None
    assert takeover_plan("WALK", None, STAND) is None
