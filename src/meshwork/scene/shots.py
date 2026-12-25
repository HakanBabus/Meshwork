"""Shots of a film: where the camera stands, how it moves, and which clips play meanwhile."""

from __future__ import annotations

import difflib
import math
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Any

import numpy as np

from ..core.math3d import as_vec3, mat4_rotate_y

if TYPE_CHECKING:
    from .scene import Scene

# The usual size of each camera move: degrees for an orbit, otherwise a share of the distance to the subject.
CAMERA_MOVES = {"still": 0.0, "orbit": 40.0, "push_in": 0.25, "pull_out": 0.25, "rise": 0.35, "drift": 0.18}
CAPTION_SPOTS = ("bottom", "middle", "top")


@dataclass(frozen=True)
class Framing:
    """What a shot needs to know about the scene, worked out once."""

    eye: np.ndarray
    target: np.ndarray
    floor: float
    leader: str = ""  # the part that `follow` keeps up with
    centre: np.ndarray | None = None


@dataclass(frozen=True)
class Shot:
    seconds: float
    view: Any = "hero"
    focus: str | None = None
    zoom: float = 1.0
    fov: float = 30.0
    eye: Any = None
    target: Any = None
    move: str = "still"
    amount: float | None = None
    path: Any = None
    play: Any = None
    follow: bool = False
    lighting: str | None = None
    fstop: float | None = None
    exposure: float = 1.0
    hide: Any = None
    caption: str = ""
    caption_at: str = "bottom"
    fade_in: float = 0.0
    fade_out: float = 0.0

    def clip_times(self, scene: Scene, t: float) -> dict[str, float]:
        """Where each clip stands `t` seconds into the shot."""
        lengths, out = scene.clips(), {}
        for clip, begin in (self.play or {}).items():
            at, length, word = t - begin, lengths[clip], clip.lower()
            repeats = word.startswith(("loop", "cycle")) or word.endswith(("loop", "cycle"))
            out[clip] = at % length if repeats and at > 0.0 else min(max(at, 0.0), length)
        return out

    def camera(self, base: Framing, t: float, moved: dict[str, np.ndarray]) -> dict[str, Any]:
        """Eye, target, and lens at time `t`."""
        eye, target = base.eye, base.target
        u = min(max(t / self.seconds, 0.0), 1.0)
        away = eye - target
        distance = float(np.linalg.norm(away))
        size = CAMERA_MOVES[self.move] if self.amount is None else float(self.amount)
        if self.path is not None:
            eye, target = _along(np.asarray(self.path, dtype=np.float64), u)
        elif self.move == "orbit":
            eye = target + mat4_rotate_y(size * (u - 0.5))[:3, :3] @ away
        elif self.move == "push_in":
            eye = target + away * (1.0 - size * u)
        elif self.move == "pull_out":
            eye = target + away * (1.0 - size * (1.0 - u))
        elif self.move == "rise":
            eye = eye + np.array([0.0, distance * size * (u - 0.5), 0.0])
        elif self.move == "drift":
            side = np.cross([0.0, 1.0, 0.0], away)
            shift = side / max(float(np.linalg.norm(side)), 1e-9) * distance * size * (u - 0.5)
            eye, target = eye + shift, target + shift
        if self.follow and base.leader in moved:
            m = moved[base.leader]
            shift = m[:3, :3] @ base.centre + m[:3, 3] - base.centre
            eye, target = eye + shift, target + shift
        shot: dict[str, Any] = {"eye": np.array([eye[0], max(eye[1], base.floor + 0.015 * distance), eye[2]]) if self.path is None and self.eye is None else eye, "target": target, "fov": self.fov}
        if self.fstop:  # as in `photo`: a full-frame lens, with small subjects treated as if shot at 1:1 scale
            shot["aperture"] = 0.012 / math.tan(math.radians(self.fov) * 0.5) / float(self.fstop) * 0.5
        return shot


def _along(keys: np.ndarray, u: float) -> tuple[np.ndarray, np.ndarray]:
    """A smooth curve through `(eye, target)` keys at even times."""
    if len(keys) == 1:
        return keys[0, 0], keys[0, 1]
    at = u * (len(keys) - 1)
    i = min(int(at), len(keys) - 2)
    s = at - i
    p0, p1, p2, p3 = (keys[min(max(k, 0), len(keys) - 1)] for k in (i - 1, i, i + 1, i + 2))
    out = 0.5 * (2 * p1 + (p2 - p0) * s + (2 * p0 - 5 * p1 + 4 * p2 - p3) * s**2 + (3 * p1 - p0 - 3 * p2 + p3) * s**3)
    return out[0], out[1]


def make_shot(scene: Scene, seconds: float, **how: Any) -> Shot:
    """A checked shot. A mistake is named here, not after minutes of rendering."""
    from ..render.environment import ENVIRONMENT_NAMES
    from ..render.pathtracer import VIEWS

    known = [f.name for f in fields(Shot)]
    for key in how:
        if key not in known:
            close = difflib.get_close_matches(key, known, 1)
            raise TypeError(f"shot(): unknown option '{key}'.{f' Did you mean {close[0]}?' if close else ''} Options: {', '.join(known)}")
    play = how.get("play") or {}
    if isinstance(play, str):
        play = {play: 0.0}
    elif not isinstance(play, dict):
        play = dict.fromkeys(play, 0.0)
    how["play"] = {str(k): float(v) for k, v in play.items()}
    if unknown := [c for c in play if c not in scene.clips()]:
        raise KeyError(f"shot(): no animation clip named {unknown}. Clips: {list(scene.clips())}. Call scene.animate() before scene.shot().")
    how["hide"] = [how["hide"]] if isinstance(how.get("hide"), str) else how.get("hide")
    shot = Shot(float(seconds), **how)
    if not 0.04 <= shot.seconds <= 600.0:
        raise ValueError(f"shot(): seconds must be between 0.04 and 600, got {seconds}")
    for label, value, options in (("move", shot.move, CAMERA_MOVES), ("caption_at", shot.caption_at, CAPTION_SPOTS), ("lighting", shot.lighting or "studio", ENVIRONMENT_NAMES)):
        if value not in options:
            raise ValueError(f"shot(): {label} is one of {', '.join(options)}, not {value!r}")
    if isinstance(shot.view, str) and shot.view not in VIEWS:
        raise ValueError(f"shot(): view is one of {', '.join(VIEWS)} or a direction (x, y, z), not {shot.view!r}")
    if shot.focus and not any(scene.match_names(shot.focus)):
        raise KeyError(f"shot(): nothing is named '{shot.focus}'")
    if not (shot.zoom > 0.0 and 1.0 <= shot.fov <= 150.0):
        raise ValueError("shot(): zoom must be above 0 and fov between 1 and 150 degrees")
    if shot.move in ("push_in", "pull_out") and shot.amount is not None and not -5.0 <= shot.amount < 0.98:
        raise ValueError(f"shot(): amount of a {shot.move} is a share of the distance below 0.98, not {shot.amount}")
    if (shot.eye is None) != (shot.target is None):
        raise ValueError("shot(): give eye and target together")
    if shot.eye is not None:
        as_vec3(shot.eye), as_vec3(shot.target)
    if shot.path is not None and (np.ndim(shot.path) != 3 or np.shape(shot.path)[1:] != (2, 3)):
        raise ValueError("shot(): path is a list of (eye, target) pairs, like [((0, 1, 3), (0, 0.5, 0)), ((2, 1, 2), (0, 0.5, 0))]")
    return shot
