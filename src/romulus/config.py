"""Load a deployment profile from config/profiles/<name>.yaml."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
PROFILES_DIR = REPO_ROOT / "config" / "profiles"


@dataclass(frozen=True)
class Limits:
    max_vx: float
    max_vy: float
    max_wz: float


@dataclass(frozen=True)
class Profile:
    name: str
    backend: str  # "fake" or "unitree"
    robot: str  # "g1" or "go2"
    domain_id: int
    interface: str
    control_rate_hz: float
    limits: Limits
    walking_policy: str = "flat"
    """`flat` for the pretrained policy, or an ONNX file from our training: learning/README.md."""
    walking_encoder: str | None = None
    """The terrain encoder's ONNX file, for a student policy."""
    walking_fallback: str | None = None
    """A blind policy's ONNX file, for the teacher to fall back on when the LiDAR fails."""
    walking_sha256: str | None = None
    """The policy file's SHA-256: the real robot only runs the file that was approved."""


def load_profile(
    name: str,
    robot: str | None = None,
    interface: str | None = None,
    walking_policy: str | None = None,
    walking_encoder: str | None = None,
    walking_fallback: str | None = None,
) -> Profile:
    """Read a profile. The other arguments override the file's values."""
    path = PROFILES_DIR / f"{name}.yaml"
    if not path.exists():
        available = sorted(p.stem for p in PROFILES_DIR.glob("*.yaml"))
        raise ValueError(f"Unknown profile '{name}'. Available: {', '.join(available)}")

    raw = yaml.safe_load(path.read_text())
    return Profile(
        name=name,
        backend=raw["backend"],
        robot=robot or raw["robot"],
        domain_id=raw["domain_id"],
        interface=interface or raw["interface"],
        control_rate_hz=raw["control_rate_hz"],
        limits=Limits(**raw["limits"]),
        walking_policy=walking_policy or raw.get("walking", {}).get("policy", "flat"),
        walking_encoder=walking_encoder or raw.get("walking", {}).get("encoder"),
        walking_fallback=walking_fallback or raw.get("walking", {}).get("fallback"),
        # An overridden policy is another file: its hash isn't the profile's.
        walking_sha256=None if walking_policy else raw.get("walking", {}).get("sha256"),
    )
