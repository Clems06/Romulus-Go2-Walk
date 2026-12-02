"""Lies the Go2 down when the walking program stops commanding it, whatever the reason.

With no motor command, the real Go2 falls (its operators saw it), and nothing inside a program that
crashed, hung or was killed can prevent that. So robot/teleop.py starts this separate process before
its first motor command, and tells it at every tick, through a pipe, which mode it is in. This
process takes over the motors when:
- the pipe closes: the program ended, by a crash, `kill -9`, or anything else;
- the program says TAKEOVER: it is ending normally (Ctrl-C, an exception), and every exit goes
  through here, so this path runs at the end of every session, not only in emergencies;
- the program has been silent for HEARTBEAT_TIMEOUT_S: it hangs. Then it is killed first, so that
  only one program commands the motors.

Taking over, it lies the robot down (control/lie_down.py) from the joint angles it reads:
- walking: all four feet back to the standing pose, then folded, then damping;
- standing up, standing or lying down: folded, then damping;
- damping: damping.
Then it damps for FINAL_DAMPING_S more, and exits: the robot is down, legs folded.

It runs in its own session, so neither Ctrl-C nor closing the terminal reaches it. Its imports are
numpy, Unitree's SDK and control/lie_down.py, to have as little as possible that can fail.

What it can't cover: the laptop itself stopping, or the Ethernet cable pulled. Only a program on the
robot's own computer could.
"""

from __future__ import annotations

import json
import os
import select
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from romulus.control.lie_down import (
    DAMPING_KD,
    LIE_DOWN_SETTLE_S,
    STAND_KD,
    STAND_KP,
    Trajectory,
    lie_down,
)

NUM_MOTORS = 12
RATE_HZ = 200
HEARTBEAT_TIMEOUT_S = 0.1
FINAL_DAMPING_S = 1.0
START_TIMEOUT_S = 10.0
READY = "READY"
TAKEOVER = "TAKEOVER"
MODES = ("PASSIVE", "STAND", "WALK", "LIE_DOWN")

# unitree_sdk2_python example/go2/low_level/unitree_legged_const.py
_POS_STOP, _VEL_STOP = 2.146e9, 16000.0
_PMSM_MODE = 0x01


class LowCommands:
    """Publishes rt/lowcmd, with the CRC without which the robot ignores it."""

    def __init__(self) -> None:
        from unitree_sdk2py.core.channel import ChannelPublisher
        from unitree_sdk2py.idl.default import unitree_go_msg_dds__LowCmd_
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowCmd_
        from unitree_sdk2py.utils.crc import CRC

        self._crc = CRC()
        self._publisher = ChannelPublisher("rt/lowcmd", LowCmd_)
        self._publisher.Init()
        message = unitree_go_msg_dds__LowCmd_()
        message.head[0], message.head[1] = 0xFE, 0xEF
        message.level_flag, message.gpio = 0xFF, 0
        for motor in message.motor_cmd:
            motor.mode = _PMSM_MODE
            motor.q, motor.dq = _POS_STOP, _VEL_STOP
            motor.kp = motor.kd = motor.tau = 0.0
        self._message = message

    def send(self, q: np.ndarray, kp: np.ndarray, kd: np.ndarray) -> None:
        for index in range(NUM_MOTORS):
            motor = self._message.motor_cmd[index]
            motor.mode = _PMSM_MODE
            motor.q = float(q[index])
            motor.dq = motor.tau = 0.0
            motor.kp, motor.kd = float(kp[index]), float(kd[index])
        self._message.crc = self._crc.Crc(self._message)
        self._publisher.Write(self._message)


@dataclass
class Watch:
    """What the guardian makes of the walking program's messages. Pure, for the tests."""

    timeout_s: float = HEARTBEAT_TIMEOUT_S

    def __post_init__(self) -> None:
        self.mode: str | None = None
        """The last mode the program reported: None until it commands the motors."""
        self.last_at: float | None = None
        self.verdict: str | None = None
        """Why to take over, once it is time to."""
        self.hung = False
        self._pending = ""

    def feed(self, now: float, data: bytes) -> None:
        """Bytes from the pipe; b"" when it closed."""
        if not data:
            self.verdict = self.verdict or "the walking program ended"
            return
        self._pending += data.decode(errors="replace")
        *lines, self._pending = self._pending.split("\n")
        for line in lines:
            line = line.strip()
            if line == TAKEOVER:
                self.verdict = self.verdict or "the walking program handed over"
            elif line in MODES:
                self.mode, self.last_at = line, now

    def check(self, now: float) -> None:
        if self.verdict is None and self.last_at is not None:
            if now - self.last_at > self.timeout_s:
                self.verdict = f"the walking program was silent for {now - self.last_at:.2f} s"
                self.hung = True


def takeover_plan(mode: str | None, q: np.ndarray | None, stand: np.ndarray) -> Trajectory | None:
    """The trajectory to lie down along, or None to damp only."""
    if q is None or mode in (None, "PASSIVE"):
        return None
    return lie_down(q, stand if mode == "WALK" else None)


class _LowState:
    def __init__(self) -> None:
        from unitree_sdk2py.core.channel import ChannelSubscriber
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowState_

        self._lock = threading.Lock()
        self.q: np.ndarray | None = None
        self._subscriber = ChannelSubscriber("rt/lowstate", LowState_)
        self._subscriber.Init(self._receive, 1)

    def _receive(self, message) -> None:
        q = np.array([motor.q for motor in message.motor_state[:NUM_MOTORS]], dtype=np.float64)
        with self._lock:
            self.q = q

    def joints(self) -> np.ndarray | None:
        with self._lock:
            return None if self.q is None else self.q.copy()


def _say(text: str) -> None:
    print(f"[guardian {time.strftime('%H:%M:%S')}] {text}", file=sys.stderr, flush=True)


def _take_over(state: _LowState, commands: LowCommands, watch: Watch, stand: np.ndarray) -> None:
    q = state.joints()
    plan = takeover_plan(watch.mode, q, stand)
    if plan is None:
        _say(f"{watch.verdict}, the robot in damping: damping {FINAL_DAMPING_S:.0f} s more.")
        end_stiff = 0.0
    else:
        _say(f"{watch.verdict}, in {watch.mode}: lying the robot down.")
        end_stiff = plan.duration + LIE_DOWN_SETTLE_S
    started = next_tick = time.monotonic()
    damping_kd = np.full(NUM_MOTORS, DAMPING_KD)
    while True:
        elapsed = time.monotonic() - started
        if elapsed > end_stiff + FINAL_DAMPING_S:
            break
        if elapsed < end_stiff:
            commands.send(plan.at(elapsed), STAND_KP, STAND_KD)
        else:
            current = state.joints()
            commands.send(
                current if current is not None else np.zeros(NUM_MOTORS),
                np.zeros(NUM_MOTORS),
                damping_kd,
            )
        next_tick += 1.0 / RATE_HZ
        time.sleep(max(0.0, next_tick - time.monotonic()))
    _say("The robot is down. Motor commands stop here.")


def main(argv: list[str]) -> int:
    config = json.loads(argv[1])
    # Its own session already keeps the terminal's signals away; these are in case.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)

    from unitree_sdk2py.core.channel import ChannelFactoryInitialize

    ChannelFactoryInitialize(config["domain_id"], config["interface"])
    state = _LowState()
    commands = LowCommands()
    stand = np.array(config["stand"], dtype=np.float64)
    print(READY, flush=True)

    stdin = sys.stdin.fileno()
    os.set_blocking(stdin, False)
    watch = Watch()
    while watch.verdict is None:
        readable, _, _ = select.select([stdin], [], [], 0.005)
        now = time.monotonic()
        if readable:
            try:
                watch.feed(now, os.read(stdin, 4096))
            except BlockingIOError:
                pass
        watch.check(now)

    if watch.mode is None:
        return 0  # the program never commanded the motors: nothing to take over
    if watch.hung:
        try:
            os.kill(config["program_pid"], signal.SIGKILL)
            _say("Killed the walking program, so that it can't command the motors any more.")
        except ProcessLookupError:
            pass
    _take_over(state, commands, watch, stand)
    return 0


class GuardianLink:
    """The walking program's side: start the guardian, report the mode, hand over at the end."""

    def __init__(self, domain_id: int, interface: str, stand: np.ndarray) -> None:
        config = {
            "domain_id": domain_id,
            "interface": interface,
            "stand": [float(value) for value in stand],
            "program_pid": os.getpid(),
        }
        env = dict(os.environ)
        package_root = str(Path(__file__).resolve().parents[2])
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [package_root, env.get("PYTHONPATH")]))
        self._process = subprocess.Popen(
            [sys.executable, "-u", "-m", "romulus.robot.guardian", json.dumps(config)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env=env,
            start_new_session=True,
        )
        self._broken = False
        ready, _, _ = select.select([self._process.stdout], [], [], START_TIMEOUT_S)
        line = self._process.stdout.readline().decode().strip() if ready else ""
        if line != READY:
            self._process.kill()
            raise RuntimeError("The guardian didn't start: refusing to command the motors")
        os.set_blocking(self._process.stdin.fileno(), False)

    def alive(self) -> bool:
        return not self._broken and self._process.poll() is None

    def report(self, mode: str) -> None:
        """At every tick, after sending the motor command."""
        self._write(f"{mode}\n")

    def hand_over(self) -> None:
        """Stop commanding the motors first: from here, the guardian does."""
        self._write(f"{TAKEOVER}\n")
        try:
            self._process.stdin.close()
        except OSError:
            pass

    def wait(self, timeout: float) -> None:
        try:
            self._process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            pass

    def _write(self, text: str) -> None:
        if self._broken:
            return
        try:
            os.write(self._process.stdin.fileno(), text.encode())
        except BlockingIOError:
            pass  # the guardian is behind: it only needs some of these
        except (BrokenPipeError, OSError, ValueError):
            self._broken = True


if __name__ == "__main__":
    sys.exit(main(sys.argv))
