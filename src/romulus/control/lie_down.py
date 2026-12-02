"""Joint trajectories that put the Go2 on the ground gently, and the gains for them.

Shared by the remote's state machine (control/teleop.py) and the guardian that takes over when the
walking program stops (robot/guardian.py). Numpy only, so that the guardian depends on as little as
possible.

Damping alone (no stiffness, some braking) lets a standing Go2 drop onto its belly, and with no
command at all the real robot falls (the operators saw it). Lying down instead folds the legs under
the body with stiff joints, so the body comes down at about 0.1 m/s.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

NUM_MOTORS = 12

# Unitree's values for the Go2 (unitree_rl_mjlab/deploy/robots/go2/config/config.yaml).
DAMPING_KD = 3.0
STAND_KP = np.array([60.0, 80.0, 80.0] * 4)
STAND_KD = np.array([5.0, 4.0, 4.0] * 4)
FOLDED = np.array([0.0, 1.36, -2.65] * 4)
"""Lying on its belly, legs folded under: where standing up starts and lying down ends."""

TO_STAND_S = 0.5
"""While walking, a leg may be in the air: first all four feet back to the standing pose."""
LIE_DOWN_S = 2.0
LIE_DOWN_SETTLE_S = 0.5
"""Stiff at the folded pose this long before damping, for the body to settle."""


@dataclass
class Trajectory:
    """Joint targets interpolated linearly between (time, pose) keyframes."""

    times: list[float]
    poses: list[np.ndarray]

    @property
    def duration(self) -> float:
        return self.times[-1]

    def at(self, t: float) -> np.ndarray:
        if t >= self.times[-1]:
            return self.poses[-1].copy()
        for index in range(1, len(self.times)):
            t0, t1 = self.times[index - 1], self.times[index]
            q0, q1 = self.poses[index - 1], self.poses[index]
            if t <= t1:
                share = (t - t0) / (t1 - t0) if t1 > t0 else 1.0
                return q0 + (q1 - q0) * share
        return self.poses[-1].copy()


def lie_down(start: np.ndarray, stand: np.ndarray | None = None) -> Trajectory:
    """From `start` to FOLDED. Through `stand` first if given: when the robot was walking."""
    start = np.asarray(start, dtype=np.float64)
    if stand is None:
        return Trajectory([0.0, LIE_DOWN_S], [start, FOLDED.copy()])
    stand = np.asarray(stand, dtype=np.float64)
    return Trajectory([0.0, TO_STAND_S, TO_STAND_S + LIE_DOWN_S], [start, stand, FOLDED.copy()])
