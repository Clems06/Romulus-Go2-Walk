"""The legs' kinematics and odometry, for the real robot without Unitree's sport mode."""

from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose

from romulus.mapping.leg_odometry import LegOdometry, base_velocity, foot_positions
from romulus.robot import go2

STAND = np.array([-0.1, 0.9, -1.8, 0.1, 0.9, -1.8, -0.1, 0.9, -1.8, 0.1, 0.9, -1.8])
LEVEL = np.array([1.0, 0.0, 0.0, 0.0])
GO2_XML = (
    Path(__file__).resolve().parents[1]
    / "third_party/src/unitree_mujoco/unitree_robots/go2/go2.xml"
)


def yawed(angle: float) -> np.ndarray:
    return np.array([np.cos(angle / 2), 0.0, 0.0, np.sin(angle / 2)])


@pytest.mark.skipif(not GO2_XML.exists(), reason="unitree_mujoco not fetched")
def test_feet_where_mujoco_puts_them():
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_path(str(GO2_XML))
    data = mujoco.MjData(model)
    rng = np.random.default_rng(0)
    for _ in range(20):
        q = STAND + rng.uniform(-0.4, 0.4, 12)
        data.qpos[:] = 0.0
        data.qpos[3] = 1.0
        for motor, name in enumerate(go2.MOTOR_JOINTS):
            data.qpos[model.joint(name).qposadr[0]] = q[motor]
        mujoco.mj_kinematics(model, data)
        expected = [data.body(f"{leg}_foot").xpos for leg in ("FR", "FL", "RR", "RL")]
        assert_allclose(foot_positions(q), np.array(expected), atol=1e-6)


def test_standing_still_is_still():
    assert_allclose(base_velocity(STAND, np.zeros(12), np.zeros(3), LEVEL), 0.0, atol=1e-12)


def test_turning_on_planted_feet_moves_the_base_around_them():
    # Turning about the feet's centre, with no joint motion, the base (behind the centre of the
    # feet, which lean forward a little) swings around it: as -w x p for the average foot.
    gyro = np.array([0.0, 0.0, 1.0])
    feet = foot_positions(STAND)
    expected = -np.cross(gyro, feet.mean(axis=0))
    assert_allclose(base_velocity(STAND, np.zeros(12), gyro, LEVEL), expected, atol=1e-9)


def test_feet_sweeping_back_carry_the_base_forward():
    # Every thigh turning forward at the same rate moves the feet backward relative to the base.
    dq = np.tile([0.0, 1.0, 0.0], 4)
    velocity = base_velocity(STAND, dq, np.zeros(3), LEVEL)
    assert velocity[0] > 0.1
    assert abs(velocity[1]) < 1e-9


def test_lifted_foot_doesnt_count():
    # The front right foot, lifted by its knee, swinging at 4 m/s: the others carry the estimate,
    # but for a few mm/s that its small weight lets through.
    q = STAND.copy()
    q[2] = -2.1
    dq = np.zeros(12)
    dq[1] = 20.0
    assert_allclose(base_velocity(q, dq, np.zeros(3), LEVEL), 0.0, atol=0.01)


def test_velocity_is_in_the_worlds_axes():
    dq = np.tile([0.0, 1.0, 0.0], 4)
    ahead = base_velocity(STAND, dq, np.zeros(3), LEVEL)
    left = base_velocity(STAND, dq, np.zeros(3), yawed(np.pi / 2))
    assert_allclose(left[:2], [-ahead[1], ahead[0]], atol=1e-9)


def test_odometry_integrates_and_keeps_history():
    odometry = LegOdometry()
    dq = np.tile([0.0, 1.0, 0.0], 4)
    speed = base_velocity(STAND, dq, np.zeros(3), LEVEL)[0]
    first = odometry.update(0.0, STAND, dq, np.zeros(3), yawed(0.3))
    assert first.z == pytest.approx(-foot_positions(STAND)[:, 2].min())
    for step in range(1, 101):
        odometry.update(step * 0.01, STAND, dq, np.zeros(3), yawed(0.3))
    pose = odometry.pose()
    assert pose.yaw == pytest.approx(0.3)
    assert np.hypot(pose.x, pose.y) == pytest.approx(speed * 1.0, rel=1e-6)
    assert np.arctan2(pose.y, pose.x) == pytest.approx(0.3)
    assert odometry.pose_at(0.5).x == pytest.approx(pose.x / 2, rel=1e-6)


def test_a_gap_in_messages_isnt_motion():
    odometry = LegOdometry()
    dq = np.tile([0.0, 1.0, 0.0], 4)
    odometry.update(0.0, STAND, dq, np.zeros(3), LEVEL)
    pose = odometry.update(5.0, STAND, dq, np.zeros(3), LEVEL)
    speed = base_velocity(STAND, dq, np.zeros(3), LEVEL)[0]
    assert pose.x == pytest.approx(speed * 0.05)


def test_ground_forces_from_the_torques_that_hold_them():
    from romulus.mapping.leg_odometry import ground_forces, leg_jacobians

    pushes = np.array([[0.0, 0.0, 40.0], [2.0, 0.0, 35.0], [0.0, -3.0, 30.0], [0.0, 0.0, 0.0]])
    jacobians = leg_jacobians(STAND)
    tau = np.concatenate([-jacobians[leg].T @ pushes[leg] for leg in range(4)])
    assert_allclose(ground_forces(STAND, tau, LEVEL), pushes, atol=1e-6)


def test_only_loaded_feet_count_when_torques_are_given():
    from romulus.mapping.leg_odometry import leg_jacobians, stance_weights

    # Front right and rear left carry the robot; the other two swing, even at ground height.
    pushes = np.array([[0, 0, 70.0], [0, 0, 2.0], [0, 0, 3.0], [0, 0, 70.0]])
    jacobians = leg_jacobians(STAND)
    tau = np.concatenate([-jacobians[leg].T @ pushes[leg] for leg in range(4)])
    assert_allclose(stance_weights(STAND, LEVEL, tau), [1, 0, 0, 1])
    # In the air, nothing pushes: the lowest feet count, as without torques.
    assert_allclose(stance_weights(STAND, LEVEL, np.zeros(12)), stance_weights(STAND, LEVEL))
