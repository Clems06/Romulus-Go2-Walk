#!/usr/bin/env bash
# Walk the Unitree Go2 with its remote. Read README.md first.
#
#   ./run.sh              the robot, on the network interface that has a 192.168.123.x address
#   ./run.sh enp3s0       the robot, on that interface
#   ./run.sh --check      show the robot's state, remote and LiDAR; send nothing to the motors
#   ./run.sh --sim        against unitree_mujoco on this machine (DDS domain 1, loopback)
#   ./run.sh --test       run the tests
#
# The first run installs everything into .venv, which takes a few minutes and needs internet.
set -euo pipefail
cd "$(dirname "$0")"

ROBOT_IP=192.168.123.161  # the Go2's onboard computer
# Unitree's SDK, at the commit this was tested with. Installed from a clone: pip installing it from
# its URL leaves out its compiled CRC library, without which the robot ignores every command.
SDK_URL=https://github.com/unitreerobotics/unitree_sdk2_python.git
SDK_COMMIT=814556d15970dd2ecf1c9984e845ca02ab07e206
SDK_DIR=third_party/unitree_sdk2_python

setup() {
    if [ -x .venv/bin/python ] && [ .venv/.installed -nt requirements.txt ]; then
        return
    fi
    local python="${PYTHON:-python3.10}"
    if ! command -v "$python" >/dev/null; then
        echo "Python 3.10 is needed: Unitree's SDK depends on cyclonedds 0.10.2, packaged for 3.10."
        echo "On Ubuntu 22.04: sudo apt install python3.10 python3.10-venv"
        echo "Or give another Python 3.10 with: PYTHON=/path/to/python3.10 ./run.sh"
        exit 1
    fi
    echo "First run: installing into .venv (a few minutes)..."
    rm -rf .venv
    "$python" -m venv .venv
    .venv/bin/pip install --quiet --upgrade pip
    .venv/bin/pip install --quiet -r requirements.txt
    if [ ! -d "$SDK_DIR/.git" ]; then
        git clone --quiet "$SDK_URL" "$SDK_DIR"
    fi
    git -C "$SDK_DIR" fetch --quiet origin "$SDK_COMMIT" 2>/dev/null || true
    git -C "$SDK_DIR" checkout --quiet "$SDK_COMMIT"
    .venv/bin/pip install --quiet -e "$SDK_DIR"
    # What the robot needs from the SDK, checked now rather than at the first motor command.
    .venv/bin/python -c "from unitree_sdk2py.utils.crc import CRC; CRC()"
    touch .venv/.installed
    echo "Installed."
}

find_interface() {
    ip -o -4 addr show | awk '$4 ~ /^192\.168\.123\./ {print $2}' | sort -u
}

interface=""
mode=(--profile real)
extra=()
for argument in "$@"; do
    case "$argument" in
        --sim) mode=(--profile mujoco) ;;
        --test)
            setup
            .venv/bin/pip install --quiet pytest
            exec .venv/bin/python -m pytest -q tests
            ;;
        -h | --help)
            sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        --*) extra+=("$argument") ;;
        *) interface="$argument" ;;
    esac
done

setup

if [ "${mode[1]}" = real ]; then
    if [ -z "$interface" ]; then
        candidates=$(find_interface)
        count=$(printf '%s' "$candidates" | grep -c . || true)
        if [ "$count" -eq 0 ]; then
            echo "No network interface has a 192.168.123.x address."
            echo "Plug the Ethernet cable into the robot, then give the laptop's port an address:"
            echo "  sudo ip addr add 192.168.123.222/24 dev <interface>"
            echo "Interfaces:"
            ip -br link | awk '{print "  " $1 "  " $2}'
            exit 1
        elif [ "$count" -gt 1 ]; then
            echo "Several interfaces are on 192.168.123.x: give one, as in ./run.sh <interface>"
            printf '  %s\n' $candidates
            exit 1
        fi
        interface="$candidates"
    fi
    echo "Interface: $interface"
    if ! ping -c 1 -W 1 "$ROBOT_IP" >/dev/null 2>&1; then
        echo "Warning: the robot ($ROBOT_IP) doesn't answer ping. Is it on and connected?"
    fi
    mode+=(--interface "$interface")
fi

PYTHONPATH=src exec .venv/bin/python -u -m romulus.robot.teleop "${mode[@]}" "${extra[@]}"
