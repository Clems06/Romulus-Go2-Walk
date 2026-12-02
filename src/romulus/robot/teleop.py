"""Walk the Go2 with the remote: the teacher policy on the L1's elevation map, at the SLAM pose.

    python -m romulus.robot.teleop --profile mujoco                  # against `make sim`
    python -m romulus.robot.teleop --profile real --interface enp3s0 --check   # no motors
    python -m romulus.robot.teleop --profile real --interface enp3s0

Buttons, modes and safety rules: control/teleop.py. Read docs/real-robot.md before the real robot.

Both profiles run the same policy file, at the same speed limits: those of
config/profiles/real.yaml, so that what was validated in simulation is what runs. On the real robot,
the file's SHA-256 must be the profile's.

What runs, in three threads and two processes:
- **Commands, at 200 Hz**: reads rt/lowstate, updates the leg odometry, and sends rt/lowcmd from
  the safety state machine. The policy steps every fourth tick, at its 50 Hz.
- **SLAM**, at each LiDAR scan: registers it at the odometry's pose when it arrived.
- **DDS**'s own, receiving messages.
- **The guardian** (robot/guardian.py), a separate process started before the first motor command.
  At every tick, this program tells it which mode it is in. When this program ends, whether it
  returns, raises, is killed or hangs, the guardian takes over the motors and lies the robot down:
  with no command, the real Go2 falls. Every exit goes through it.

The policy's pose is SLAM's at the last scan, moved on by the odometry since. Its height scan comes
from its own elevation map of the LiDAR, as in simulation (control/walkers.MapScanWalker). There is
no blind fallback: while the map can't be trusted, the command is held at zero and the robot stands
in place (`_Perception.hold_reason`).

What the real robot needs that the simulator doesn't, all done here:
- Unitree's sport mode releases the motors first (asked at the terminal).
- Each rt/lowcmd carries a CRC, or the robot ignores it.
- No other program may be sending rt/lowcmd.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import signal
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from romulus.config import REPO_ROOT, Limits, Profile, load_profile
from romulus.control.policy import MjlabPolicy
from romulus.control.teleop import (
    BatterySettings,
    Reading,
    Remote,
    TeleopController,
    parse_remote,
    tilt,
)
from romulus.control.walkers import MapScanWalker, ground_ahead_seen, scan_from_map
from romulus.geometry import scan_offsets
from romulus.interfaces import Pose3D, RobotState
from romulus.mapping.leg_odometry import LegOdometry
from romulus.mapping.slam import ScanMatchingSlam, _predict
from romulus.robot.guardian import GuardianLink, LowCommands

NUM_MOTORS = 12
COMMAND_RATE_HZ = 200
STATE_TIMEOUT_S = 10.0
FIRST_SCAN_TIMEOUT_S = 10.0
EXIT_DAMPING_S = 2.0
"""Without the guardian: damping this long after lying down, before the program ends."""
EXIT_LIE_DOWN_S = 5.0
GUARDIAN_WAIT_S = 6.0
"""Long enough for the guardian to lie the robot down from walking, and to show its messages."""
STATUS_EVERY_S = 1.0

LIDAR_SILENT_S = 0.5
SLAM_JUMP_M = 0.10
SLAM_JUMP_RAD = 0.10
SLAM_JUMP_HOLD_S = 1.0
MIN_GROUND_AHEAD = 0.6
"""The share of the scan ahead that the map must know, as GuardedWalker.BLIND_BELOW."""
BODY_HEIGHT_RANGE_M = (0.15, 0.45)
"""The map's ground under the body, below the base. Standing, it is about 0.3 m: outside this,
the LiDAR's frame or the pose is wrong, and the scan would mislead the policy."""
UNDER_BODY_M = (0.2, 0.1)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class _LowState:
    """The newest rt/lowstate message and when it arrived."""

    def __init__(self) -> None:
        from unitree_sdk2py.core.channel import ChannelSubscriber
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowState_

        self._lock = threading.Lock()
        self._message, self._received_at = None, 0.0
        self._subscriber = ChannelSubscriber("rt/lowstate", LowState_)
        self._subscriber.Init(self._receive, 1)

    def _receive(self, message) -> None:
        now = time.monotonic()
        with self._lock:
            self._message, self._received_at = message, now

    def latest(self):
        with self._lock:
            return self._message, self._received_at


def _reading(message, received_at: float, now: float, has_battery: bool) -> Reading:
    motors = message.motor_state[:NUM_MOTORS]
    return Reading(
        q=np.array([motor.q for motor in motors], dtype=np.float64),
        dq=np.array([motor.dq for motor in motors], dtype=np.float64),
        gyro=np.array(message.imu_state.gyroscope, dtype=np.float64),
        quaternion=np.array(message.imu_state.quaternion, dtype=np.float64),
        age_s=now - received_at,
        battery_pct=float(message.bms_state.soc) if has_battery else None,
        tau=np.array([motor.tau_est for motor in motors], dtype=np.float64),
    )


def _update_odometry(state: _LowState, odometry: LegOdometry, last_message):
    """Feed the odometry the newest state message, if it is new. Returns it."""
    message, received_at = state.latest()
    if message is not None and message is not last_message:
        motors = message.motor_state[:NUM_MOTORS]
        odometry.update(
            received_at,
            np.array([motor.q for motor in motors]),
            np.array([motor.dq for motor in motors]),
            np.array(message.imu_state.gyroscope),
            np.array(message.imu_state.quaternion),
            np.array([motor.tau_est for motor in motors]),
        )
    return message


class _Perception:
    """SLAM in its own thread, and whether the policy's map can be trusted."""

    def __init__(self, odometry: LegOdometry, walker: _TeleopWalker | None = None) -> None:
        from romulus.robot.sensors import DdsLidar

        self.odometry, self.walker = odometry, walker
        self.lidar = DdsLidar()
        self.slam = ScanMatchingSlam()
        self._lock = threading.Lock()
        self._anchor: tuple[Pose3D, Pose3D] | None = None
        """SLAM's estimate at the last scan, and the odometry's pose then."""
        self.last_scan_at: float | None = None
        self.scans = 0
        self.slam_seconds = 0.0
        self.jumps = 0
        self.last_jump: str | None = None
        self.last_jump_at = -math.inf
        self.failure: str | None = None
        self._seen_jumps = 0
        self.ground_ahead = 0.0
        self.body_height: float | None = None
        self._stop = threading.Event()
        self._active = threading.Event()
        self._thread = threading.Thread(target=self._run, name="slam", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)

    def begin(self) -> None:
        """Start SLAM and the policy's map over, from the control thread, once the robot has
        stood up: scans taken while it lay, got up, or hung from the simulator's band, at a pose
        the odometry knows least well, would stay in the map and skew registration (in
        `unitree_mujoco`, SLAM crept 0.4 m in 8 s standing still)."""
        if self._active.is_set():
            return
        self.slam = ScanMatchingSlam()
        with self._lock:
            self._anchor = None
        if self.walker is not None:
            self.walker.forget_map()
        self._active.set()

    def lidar_publishes(self) -> bool:
        return self.lidar.scan() is not None

    def _run(self) -> None:
        last_stamp = None
        try:
            while not self._stop.is_set():
                cloud = self.lidar.scan() if self._active.is_set() else None
                if cloud is None or cloud.stamp == last_stamp:
                    time.sleep(0.005)
                    continue
                last_stamp = cloud.stamp
                when = cloud.received_at if cloud.received_at is not None else time.monotonic()
                odom = self.odometry.pose_at(when)
                if odom is None:
                    continue
                with self._lock:
                    anchor = self._anchor
                predicted = odom if anchor is None else _predict(anchor[0], anchor[1], odom)
                started = time.monotonic()
                estimate = self.slam.update(RobotState(stamp=when, odom=odom), cloud)
                self.slam_seconds += time.monotonic() - started
                moved = math.hypot(estimate.x - predicted.x, estimate.y - predicted.y)
                moved = math.hypot(moved, estimate.z - predicted.z)
                turned = abs(math.remainder(estimate.yaw - predicted.yaw, math.tau))
                if moved > SLAM_JUMP_M or turned > SLAM_JUMP_RAD:
                    self.jumps += 1
                    self.last_jump = f"{moved:.2f} m and {math.degrees(turned):.0f} degrees"
                    self.last_jump_at = time.monotonic()
                with self._lock:
                    self._anchor = (estimate, odom)
                    self.last_scan_at = time.monotonic()
                    self.scans += 1
        except Exception as error:  # noqa: BLE001 (reported, and holds the robot still)
            self.failure = f"SLAM failed: {error!r}"

    def pose(self) -> Pose3D:
        """SLAM's pose at the last scan, moved on by the odometry since; odometry's before."""
        odom = self.odometry.pose()
        with self._lock:
            anchor = self._anchor
        if anchor is None:
            return odom
        return _predict(anchor[0], anchor[1], odom)

    def refresh(self) -> None:
        """Bring the policy's map up to date, from the control thread, at the policy's rate."""
        if self.walker is None or self.odometry.pose() is None or not self._active.is_set():
            return
        if self.jumps != self._seen_jumps:
            # Scans placed before and after the jump don't agree: start the map over.
            self._seen_jumps = self.jumps
            self.walker.forget_map()
        pose = self.pose()
        self.ground_ahead, self.body_height = self.walker.observe(pose)

    def hold_reason(self) -> str | None:
        """Why the policy's height scan can't be trusted now, or None."""
        now = time.monotonic()
        if self.failure is not None:
            return self.failure
        if not self._active.is_set():
            return "not stood up yet"
        if self.last_scan_at is None:
            return "no LiDAR scan yet"
        if now - self.last_scan_at > LIDAR_SILENT_S:
            return f"the LiDAR is silent for {now - self.last_scan_at:.1f} s"
        if now - self.last_jump_at < SLAM_JUMP_HOLD_S:
            return f"SLAM corrected the pose by {self.last_jump}"
        if self.ground_ahead < MIN_GROUND_AHEAD:
            return f"only {self.ground_ahead:.0%} of the ground ahead is mapped"
        low, high = BODY_HEIGHT_RANGE_M
        if self.body_height is None or not low <= self.body_height <= high:
            height = "unknown" if self.body_height is None else f"{self.body_height:.2f} m"
            return f"the map puts the ground {height} below the base: check the LiDAR's frame"
        return None


class _TeleopWalker(MapScanWalker):
    """The teacher on its LiDAR map, whose map is kept up to date while standing too."""

    def __init__(self, policy: MjlabPolicy, pose: Callable[[], Pose3D]) -> None:
        from romulus.robot.sensors import DdsLidar

        super().__init__(policy, DdsLidar(), pose)
        offsets = scan_offsets()
        half_length, half_width = UNDER_BODY_M
        self._under_body = (np.abs(offsets[:, 0]) <= half_length) & (
            np.abs(offsets[:, 1]) <= half_width
        )

    def reset(self) -> None:
        """The policy starts over, as at the start of an episode. The map stays: it was built
        while standing, and walking may only start once it shows the ground."""
        self.policy.reset()

    def forget_map(self) -> None:
        self._map.reset()

    def observe(self, pose: Pose3D) -> tuple[float, float]:
        """Add the newest scan to the map. Returns the share of the ground ahead it knows, and
        the median height of the base above the ground under the body."""
        self._map.update(pose)
        grid = self._map.map.grid()
        heights = scan_from_map(grid, pose)
        return ground_ahead_seen(grid, pose), float(np.median(heights[self._under_body]))


def _load_policy(path: Path, sha256: str | None, real: bool) -> MjlabPolicy:
    if not path.exists():
        raise SystemExit(f"Policy not found: {path}. Copy it there: see config/profiles/real.yaml")
    digest = file_sha256(path)
    if real and sha256 is None:
        raise SystemExit("The real profile must give the policy's sha256")
    if sha256 is not None and digest != sha256:
        raise SystemExit(f"{path} has SHA-256 {digest}, not the approved {sha256}")
    policy = MjlabPolicy(path)
    if not policy.needs_height_scan or policy.needs_terrain:
        raise SystemExit(f"{path} isn't a teacher policy: this program feeds it the LiDAR's map")
    return policy


CHECKLIST_HEADING = "## On-site checklist"
CHECKLIST_FILES = ("docs/real-robot.md", "README.md")
"""Where the checklist is: in this repo, then in the operators' (scripts/export_go2_walk.py)."""


def _checklist() -> str:
    for name in CHECKLIST_FILES:
        path = REPO_ROOT / name
        if path.exists() and CHECKLIST_HEADING in path.read_text():
            return path.read_text().split(CHECKLIST_HEADING)[-1]
    raise SystemExit(f"No '{CHECKLIST_HEADING}' in {' or '.join(CHECKLIST_FILES)}")


def _confirm(prompt: str) -> bool:
    try:
        return input(f"{prompt} Type yes to go on: ").strip().lower() == "yes"
    except EOFError:
        return False


def _nobody_else_commands() -> bool:
    """False if another program is sending rt/lowcmd, as Unitree's deployment checks."""
    from unitree_sdk2py.core.channel import ChannelSubscriber
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowCmd_

    received = threading.Event()
    subscriber = ChannelSubscriber("rt/lowcmd", LowCmd_)
    subscriber.Init(lambda _message: received.set(), 1)
    received.wait(0.5)
    subscriber.Close()
    return not received.is_set()


def _release_sport_mode() -> bool:
    """Make Unitree's onboard controller let go of the motors, if it holds them."""
    from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
    from unitree_sdk2py.go2.sport.sport_client import SportClient

    switcher = MotionSwitcherClient()
    switcher.SetTimeout(5.0)
    switcher.Init()
    status, result = switcher.CheckMode()
    if status != 0 or result is None:
        print(f"Can't read the robot's motion mode (code {status}).", file=sys.stderr)
        return False
    if not result.get("name"):
        print("Sport mode is off.")
        return True
    print(f"The robot's own controller is on ('{result['name']}').")
    if not _confirm(
        "It will lie the robot down and switch off, leaving the motors to this program."
    ):
        return False
    sport = SportClient()
    sport.SetTimeout(5.0)
    sport.Init()
    for _ in range(10):
        sport.StandDown()
        switcher.ReleaseMode()
        time.sleep(1.0)
        status, result = switcher.CheckMode()
        if status == 0 and result is not None and not result.get("name"):
            print("Sport mode is off.")
            return True
    print("Sport mode didn't switch off.", file=sys.stderr)
    return False


def _remote_from_state(message) -> Remote:
    return parse_remote(message.wireless_remote) if message is not None else Remote()


class _Log:
    """What the robot did, at the policy's rate, saved as .npz on exit: evidence for approval."""

    def __init__(self) -> None:
        self.rows: dict[str, list] = {}

    def add(self, now, controller, reading, targets, perception) -> None:
        if reading is None:
            return
        odom = perception.odometry.pose()
        pose = perception.pose()
        command = controller.command
        values = {
            "time": now,
            "received_at": now - reading.age_s,
            "mode": controller.mode.value,
            "q": reading.q,
            "dq": reading.dq,
            "tau": reading.tau,
            "gyro": reading.gyro,
            "quaternion": reading.quaternion,
            "target": targets.q,
            "kp": targets.kp,
            "command": (command.vx, command.vy, command.wz),
            "odometry": _pose_tuple(odom),
            "pose": _pose_tuple(pose),
            "ground_ahead": perception.ground_ahead,
            "body_height": np.nan if perception.body_height is None else perception.body_height,
            "tilt": tilt(reading.quaternion),
            "holding": controller.holding or "",
        }
        for name, value in values.items():
            self.rows.setdefault(name, []).append(value)

    def save(self, path: Path) -> None:
        if not self.rows:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **{name: np.array(rows) for name, rows in self.rows.items()})
        print(f"Log saved: {path}")


def _pose_tuple(pose: Pose3D | None) -> tuple[float, ...]:
    if pose is None:
        return (np.nan,) * 6
    return (pose.x, pose.y, pose.z, pose.roll, pose.pitch, pose.yaw)


def run(
    profile: Profile,
    policy_path: Path,
    sha256: str | None,
    limits: Limits,
    *,
    check_only: bool = False,
    remote_source: Callable[[object], Remote] = _remote_from_state,
    stop: threading.Event | None = None,
    on_tick: Callable[[TeleopController, Reading | None], None] | None = None,
    log_path: Path | None = None,
    ask: bool = True,
    guardian: bool = True,
) -> int:
    """Run until Ctrl-C or `stop`. `remote_source` and `on_tick` are for scripted checks in
    simulation (simulation/mujoco/teleop_check.py). `guardian=False` is for simulation only, to
    measure what happens without it (simulation/mujoco/crash_check.py)."""
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize

    real = profile.name == "real"
    stop = stop or threading.Event()
    if real and (profile.interface.startswith("SET_") or profile.interface == "lo"):
        raise SystemExit("Give the robot's wired interface with --interface (see `ip link`)")
    policy = _load_policy(policy_path, sha256, real)
    print(f"Policy: {policy_path} ({file_sha256(policy_path)[:12]})")
    print(f"Limits: vx {limits.max_vx} m/s, vy {limits.max_vy} m/s, wz {limits.max_wz} rad/s")

    if real and not check_only and ask:
        print(_checklist())
        if not _confirm("Is every item of this checklist done?"):
            return 1

    ChannelFactoryInitialize(profile.domain_id, profile.interface)
    state = _LowState()
    deadline = time.monotonic() + STATE_TIMEOUT_S
    while state.latest()[0] is None:
        if time.monotonic() > deadline:
            print(f"No rt/lowstate on {profile.interface}, domain {profile.domain_id}.")
            return 1
        time.sleep(0.01)
    print("Robot state received.")

    odometry = LegOdometry()
    walker = _TeleopWalker(policy, pose=lambda: perception.pose())
    perception = _Perception(odometry, walker)

    if check_only:
        return _check(state, odometry, perception, real, stop)

    if not _nobody_else_commands():
        print("Another program is sending rt/lowcmd: stop it first.", file=sys.stderr)
        return 1
    if real and not _release_sport_mode():
        return 1

    perception.start()
    deadline = time.monotonic() + FIRST_SCAN_TIMEOUT_S
    last_message = None
    while not perception.lidar_publishes():
        if time.monotonic() > deadline:
            print("No LiDAR scan on rt/utlidar/cloud: the policy can't walk without it.")
            perception.stop()
            return 1
        # SLAM places each scan at the odometry's pose, so the odometry must run meanwhile.
        last_message = _update_odometry(state, odometry, last_message)
        time.sleep(1.0 / COMMAND_RATE_HZ)

    controller = TeleopController(
        walker,
        limits,
        hold_reason=perception.hold_reason,
        battery=BatterySettings() if real else None,
    )
    if not guardian and real:
        raise SystemExit("The guardian can only be left out in simulation")
    link = None
    try:
        if guardian:
            link = GuardianLink(profile.domain_id, profile.interface, walker.stand)
    except RuntimeError as error:
        print(error, file=sys.stderr)
        perception.stop()
        return 1
    if link is not None:
        print("Guardian started: if this program stops, it lies the robot down.")
    commands = LowCommands()
    log = _Log()
    print(
        "\nReady, in PASSIVE (damping). L2+Up: stand up. R2+A: walk, steering with L1 held.\n"
        "L2+Down: lie down. L2+B: damping, at any time. Ctrl-C: lie down, then exit.\n"
    )

    def interrupt(_signal, _frame) -> None:
        stop.set()

    previous_sigterm = signal.signal(signal.SIGTERM, interrupt)
    period = 1.0 / COMMAND_RATE_HZ
    steps_per_policy = round(COMMAND_RATE_HZ / policy.rate_hz)
    tick, next_tick = 0, time.monotonic()
    worst_late, next_status = 0.0, time.monotonic() + STATUS_EVERY_S
    try:
        while not stop.is_set():
            now = time.monotonic()
            worst_late = max(worst_late, now - next_tick)
            last_message = _update_odometry(state, odometry, last_message)
            message, received_at = state.latest()
            reading = _reading(message, received_at, now, real)
            if tick % steps_per_policy == 0:
                perception.refresh()
            targets = controller.update(now, reading, remote_source(message))
            commands.send(targets.q, targets.kp, targets.kd)
            if link is not None:
                link.report(controller.mode.value)
                if not link.alive():
                    print("The guardian stopped: lying down, then the program ends.", flush=True)
                    break
            if controller.has_stood:
                perception.begin()
            if tick % steps_per_policy == 0:
                log.add(now, controller, reading, targets, perception)
            for event in controller.events:
                print(f"[{time.strftime('%H:%M:%S')}] {event}")
            controller.events.clear()
            if on_tick is not None:
                on_tick(controller, reading)
            if now >= next_status:
                _status(controller, reading, perception, worst_late)
                worst_late, next_status = 0.0, now + STATUS_EVERY_S

            tick += 1
            next_tick += period
            delay = next_tick - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            else:
                next_tick = time.monotonic()
    except KeyboardInterrupt:
        pass
    finally:
        # Whatever ended the loop, the robot must not keep the last command, nor lose all commands.
        if link is not None and link.alive():
            link.hand_over()  # this program sends nothing to the motors from here
            print("Handed over to the guardian, which lies the robot down.", flush=True)
        else:
            _lie_down_here(controller, state, commands, real)
        perception.stop()
        signal.signal(signal.SIGTERM, previous_sigterm)
        if log_path is not None:
            log.save(log_path)
        if link is not None:
            link.wait(GUARDIAN_WAIT_S)
    return 0


def _lie_down_here(controller, state, commands, real) -> None:
    """With no guardian to hand over to: lie down from this program, then damp, then end."""
    period = 1.0 / COMMAND_RATE_HZ
    controller.lie_down(time.monotonic(), "exit")
    print("Lying down, then damping, then exit.", flush=True)
    end_lying = time.monotonic() + EXIT_LIE_DOWN_S
    damping_from = None
    while True:
        now = time.monotonic()
        if damping_from is None and (controller.mode.value == "PASSIVE" or now > end_lying):
            controller.damp(now, "exit")
            damping_from = now
        if damping_from is not None and now - damping_from > EXIT_DAMPING_S:
            return
        message, received_at = state.latest()
        targets = controller.update(now, _reading(message, received_at, now, real), Remote())
        commands.send(targets.q, targets.kp, targets.kd)
        time.sleep(period)


def _status(controller, reading, perception, worst_late) -> None:
    command = controller.command
    pose = perception.pose()
    scan_time = perception.slam_seconds / max(perception.scans, 1)
    battery = "" if reading.battery_pct is None else f" battery {reading.battery_pct:.0f}%"
    print(
        f"{controller.mode.value:8} cmd ({command.vx:+.2f}, {command.vy:+.2f}, {command.wz:+.2f})"
        f" pose ({pose.x:+.2f}, {pose.y:+.2f}, {math.degrees(pose.yaw):+.0f} deg)"
        f" ahead {perception.ground_ahead:.0%} under {perception.body_height or 0:.2f} m"
        f" tilt {math.degrees(tilt(reading.quaternion)):.0f} deg{battery}"
        f" | SLAM {perception.scans} scans {scan_time * 1000:.0f} ms, {perception.jumps} jumps"
        f" | late {worst_late * 1000:.0f} ms"
        + (f" | HOLD: {controller.holding}" if controller.holding else "")
    )


def _check(state, odometry, perception, real, stop) -> int:
    """Show what the robot sends, with no command: the remote, IMU, battery, LiDAR and odometry.
    For the first minutes on the real robot, and to check the remote's buttons."""
    print("Check mode: nothing is sent to the motors. Ctrl-C to quit.")
    perception.start()
    perception.begin()
    last_message, next_refresh, next_print = None, 0.0, 0.0
    try:
        while not stop.is_set():
            # The odometry integrates every state message, as when walking.
            time.sleep(1.0 / COMMAND_RATE_HZ)
            now = time.monotonic()
            last_message = _update_odometry(state, odometry, last_message)
            message, received_at = state.latest()
            reading = _reading(message, received_at, now, real)
            if now >= next_refresh:
                perception.refresh()
                next_refresh = now + 0.02
            if now < next_print:
                continue
            next_print = now + 0.5
            remote = parse_remote(message.wireless_remote)
            cloud = perception.lidar._latest.get()
            frame = cloud.header.frame_id if cloud is not None else "none"
            odom, pose = odometry.pose(), perception.pose()
            battery = f"{reading.battery_pct:.0f}%" if reading.battery_pct is not None else "n/a"
            print(
                f"remote {sorted(remote.buttons)} L ({remote.lx:+.2f}, {remote.ly:+.2f})"
                f" R ({remote.rx:+.2f}, {remote.ry:+.2f}) | tilt "
                f"{math.degrees(tilt(reading.quaternion)):.0f} deg, battery {battery}"
                f" | LiDAR '{frame}', {perception.scans} scans | odometry ({odom.x:+.2f},"
                f" {odom.y:+.2f}, {odom.z:+.2f}) SLAM ({pose.x:+.2f}, {pose.y:+.2f}, {pose.z:+.2f},"
                f" {math.degrees(pose.yaw):+.0f} deg) | ground ahead {perception.ground_ahead:.0%},"
                f" under the body {perception.body_height or 0:.2f} m below"
                f" | why it would hold: {perception.hold_reason() or 'nothing'}"
            )
    except KeyboardInterrupt:
        pass
    finally:
        perception.stop()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="romulus.robot.teleop", description=__doc__.split("\n")[0]
    )
    parser.add_argument("--profile", choices=["mujoco", "real"], default="mujoco")
    parser.add_argument("--interface", help="the robot's wired interface, for --profile real")
    parser.add_argument(
        "--policy", metavar="ONNX", help="another teacher policy, in simulation only"
    )
    parser.add_argument(
        "--check", action="store_true", help="show the robot's state and remote; send nothing"
    )
    args = parser.parse_args(argv)

    profile = load_profile(args.profile, interface=args.interface)
    approved = load_profile("real")
    if args.policy and profile.name == "real":
        parser.error("--policy is for simulation: the real robot runs the profile's policy")
    path = Path(args.policy or approved.walking_policy)
    path = path if path.is_absolute() else REPO_ROOT / path
    sha256 = None if args.policy else approved.walking_sha256
    log_path = REPO_ROOT / "runs/teleop" / f"{profile.name}-{time.strftime('%Y%m%d-%H%M%S')}.npz"
    return run(profile, path, sha256, approved.limits, check_only=args.check, log_path=log_path)


if __name__ == "__main__":
    sys.exit(main())
