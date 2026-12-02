# Go2: learned walking with the remote

The Unitree Go2 walks with a policy trained in simulation, and you steer it with the Go2's own
remote. Only walking is here: no mission, no navigation.

The policy runs on a laptop connected to the robot by Ethernet. It sends the motors joint targets
50 times a second. It sees the ground through the robot's L1 LiDAR, as a height map around its
feet. Unitree's own walking controller (sport mode) is switched off while it runs.

## Run it

On a laptop with **Ubuntu 22.04** (Python 3.10) and internet for the first run:

```bash
git clone https://github.com/Clems06/Romulus-Go2-Walk.git && cd Romulus-Go2-Walk
./run.sh --check     # first: shows the robot's state and remote, sends nothing to the motors
./run.sh             # walks
```

`run.sh` installs everything into `.venv` the first time, which takes a few minutes. It finds the
Ethernet port connected to the robot: the one with a `192.168.123.x` address. If it has none:

```bash
ip -br link                                      # find the Ethernet port's name, say enp3s0
sudo ip addr add 192.168.123.222/24 dev enp3s0   # any free address on 192.168.123.x
```

If several ports have such an address, name one: `./run.sh enp3s0`.

Before it starts, the program asks you to confirm the checklist at the end of this page. Then, if
Unitree's sport mode is on, it asks before switching it off: the robot lies down first.

## The remote

| Buttons | What it does |
|---|---|
| **L2 + B** | **Stop: damping, at once, from any mode.** The motors only brake, and the robot sinks to the ground |
| L2 + Up | Stand up: legs folded, then to the standing pose |
| R2 + A | Start walking. The robot only walks once it is standing. It stands in place until the sticks move |
| **Hold L1** + left stick | Walk forward, back, sideways |
| **Hold L1** + right stick | Turn |
| Release L1 | Stand in place (dead man's switch) |
| L2 + Down | Lie down, then damping |
| Ctrl-C on the laptop | Damping for 2 s, then the program ends |

For combos, hold the first button and press the second. The program starts in damping and never
moves on its own. Top speeds are 0.3 m/s forward, 0.2 m/s sideways and 0.4 rad/s turning
(`config/profiles/real.yaml`).

## What the program does for safety

- **Damping on any fault:**
  - no message from the robot for 0.1 s;
  - the body tilted more than 57°;
  - a joint faster than its limit;
  - a policy output that isn't valid.
- **Standing in place when it can't see the ground:** it holds the robot in place, and won't
  start walking, while any of these holds. The terminal says which.
  - the LiDAR has been silent for 0.5 s;
  - its position estimate jumps;
  - it hasn't mapped the ground ahead;
  - the ground under the robot is at an impossible height.
- **Battery:** won't stand below 20%, lies down below 10%.
- **At startup** it refuses to run if another program sends motor commands, or if the policy file
  isn't the approved one (its SHA-256 is in `config/profiles/real.yaml`).
- Every run is logged in `runs/teleop/`.

### What it can't do

- **If this program stops, the remote does nothing.** The laptop reads the remote, so a crash, a
  frozen laptop or a pulled Ethernet cable leaves the motors on their last command. Someone must be
  ready to hold the robot or cut its power, and the cable must not be pulled or tripped on.
- **It has never run on a real Go2.** It was tested in Unitree's simulator, `unitree_mujoco`: stand
  up, walk, turn, lie down, the LiDAR cut while walking, a second program refused. Expect the real
  robot to do worse.

## First time on a robot

1. **Robot lying down, nothing sent to the motors:** `./run.sh --check`. Check:
   - every button and stick of the remote shows up;
   - the tilt reads near 0°;
   - the battery reads;
   - the LiDAR has scans (its frame's name is printed);
   - "why it would hold" makes sense.

   Switch the remote off and see what it reads.
2. **Robot on its harness or gantry, feet just off the ground:** `./run.sh`. Use L2 + Up, then
   L2 + B, several times. Then R2 + A, with the sticks still, then L2 + B.
3. **Feet on the ground:** L2 + Up. Once it stands, "under" in the status line should read about
   0.28 m. R2 + A, then hold L1 and walk a little. Release L1, then L2 + Down.
4. Only then go further or faster.

Things only the real robot can tell, to check in step 1 and report back:

- the LiDAR topic's frame;
- whether the LiDAR keeps publishing with sport mode off;
- what the motors do when commands stop.

## Files

- `run.sh`: setup and launch.
- `config/profiles/real.yaml`: speed limits, and the policy file and its SHA-256.
- `policy/`: the walking policy (ONNX).
- `src/romulus/robot/teleop.py`: the program.
- `src/romulus/control/teleop.py`: the remote and the safety rules.
- `src/romulus/mapping/`: odometry, SLAM and height map.
- `tests/`: `./run.sh --test`.
- `SOURCE.md`: where this was exported from.

## On-site checklist

- [ ] A mentor is present and knows what the test will do.
- [ ] One person holds the remote, with no other job, and knows L2 + B.
- [ ] Someone is ready to hold the robot or cut its power if the laptop's program stops: the
      remote then does nothing.
- [ ] Area clear of people. The Ethernet cable can't be pulled or tripped on.
- [ ] Robot on its harness or gantry for the first runs.
- [ ] `./run.sh --check` done, and every remote button checked in it.
- [ ] Battery above 20%.
- [ ] Everyone knows the stop signal.
