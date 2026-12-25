"""Moving groups and their animation clips: a lid that opens, a crank that turns, parts that fly in and assemble."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..core.math3d import mat4_from_quat, mat4_scale, mat4_translate, quat_about, quat_multiply

KEYS_PER_SECOND = 30  # for moves with a changing speed, so engines that read straight lines between keys show the same curve
MAX_TURN = 45.0  # degrees between two keys. Engines take the short way round, so this has to stay well under 180
SMALLEST = 1e-3  # a scale of zero has no inverse, and some engines drop such a node


def _spring(u: float) -> float:
    return 1.0 - math.exp(-6.5 * u) * math.cos(11.0 * u) if u < 1.0 else 1.0


def _bounce(u: float) -> float:
    for limit, middle, floor in ((1 / 2.75, 0.0, 0.0), (2 / 2.75, 1.5 / 2.75, 0.75), (2.5 / 2.75, 2.25 / 2.75, 0.9375)):
        if u < limit:
            return 7.5625 * (u - middle) ** 2 + floor
    return 7.5625 * (u - 2.625 / 2.75) ** 2 + 0.984375 if u < 1.0 else 1.0


EASES = {
    "soft": lambda u: u * u * (3.0 - 2.0 * u),  # starts and stops gently
    "even": lambda u: u,
    "in": lambda u: u * u,  # speeds up, like a fall
    "out": lambda u: u * (2.0 - u),  # slows down, like a throw
    "spring": _spring,  # runs past the end and settles
    "bounce": _bounce,  # drops and hops, like a ball
}


@dataclass(frozen=True)
class Move:
    """One turn, slide, or change of size of a moving group inside a clip, in the axes of what carries the group."""

    clip: str
    axis: tuple[float, float, float] = (0.0, 1.0, 0.0)
    degrees: float = 0.0
    slide: tuple[float, float, float] = (0.0, 0.0, 0.0)
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0)
    start: float = 0.0
    seconds: float = 1.0
    back: bool = False
    arrive: bool = False
    ease: str = "soft"

    @property
    def end(self) -> float:
        return self.start + self.seconds

    @property
    def pace(self) -> float:
        """Degrees per second."""
        return abs(self.degrees) * (2 if self.back else 1) / self.seconds

    def amount(self, t: float) -> float:
        """How far from rest the move is at time `t`: 0 at rest, 1 at full travel."""
        u = min(max((t - self.start) / self.seconds, 0.0), 1.0)
        if self.back:
            u = 1.0 - abs(2.0 * u - 1.0)
        return 1.0 - EASES[self.ease](u) if self.arrive else EASES[self.ease](u)

    def times(self) -> np.ndarray:
        legs = 2 if self.back else 1
        steps = math.ceil(abs(self.degrees) / MAX_TURN)
        if self.ease != "even":
            steps = max(steps, min(math.ceil(self.seconds / legs * KEYS_PER_SECOND), 120), 8)
        return np.linspace(self.start, self.end, legs * max(steps, 1) + 1)


@dataclass
class Mover:
    """Parts that stay one node of their own in the exported file, turning about `pivot`."""

    patterns: tuple[str, ...]
    pivot: str | tuple[float, float, float]
    parent: str | None = None
    moves: list[Move | Track] = field(default_factory=list)

    def pose(self, clip: str, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Rotation as a quaternion (x, y, z, w), offset, and scale at time `t`."""
        turn, offset, scale = np.array([0.0, 0.0, 0.0, 1.0]), np.zeros(3), np.ones(3)
        for move in self.moves:
            if move.clip == clip and isinstance(move, Track):
                q, slide, size = move.at(t)
                turn, offset, scale = quat_multiply(q, turn), offset + slide, scale * size
            elif move.clip == clip:
                a = move.amount(t)
                turn = quat_multiply(quat_about(move.axis, move.degrees * a), turn)
                offset = offset + np.asarray(move.slide) * a
                scale = scale * (1.0 + (np.asarray(move.scale) - 1.0) * a)
        return turn, offset, np.maximum(scale, SMALLEST)

    def matrix(self, clip: str, t: float, at: np.ndarray) -> np.ndarray:
        """The same as a matrix about the pivot position `at`."""
        turn, offset, scale = self.pose(clip, t)
        return mat4_translate(*(at + offset)) @ mat4_from_quat(turn) @ mat4_scale(*scale) @ mat4_translate(*-at)

    def key_times(self, clip: str, length: float) -> np.ndarray:
        found = [m.times() for m in self.moves if m.clip == clip]
        return np.unique(np.round(np.concatenate([[0.0, length], *found]), 4))


@dataclass(frozen=True)
class Track:
    """Free keyframes: at each time a turn, an offset, and a size. Works next to `Move` in the same list."""

    clip: str
    keys: tuple[float, ...]
    turns: tuple[tuple[tuple[float, float, float], float], ...]  # axis and degrees
    slides: tuple[tuple[float, float, float], ...]
    scales: tuple[tuple[float, float, float], ...]
    ease: str = "soft"
    arrive: bool = False

    @property
    def end(self) -> float:
        return self.keys[-1]

    @property
    def pace(self) -> float:
        """Degrees per second at the fastest."""
        return max(abs(b[1] - a[1]) / (t1 - t0) for a, b, t0, t1 in zip(self.turns, self.turns[1:], self.keys, self.keys[1:]))

    @property
    def degrees(self) -> float:
        return sum(abs(b[1] - a[1]) for a, b in zip(self.turns, self.turns[1:])) or max(abs(t[1]) for t in self.turns)

    @property
    def slide(self) -> tuple[float, float, float]:
        return max(self.slides, key=lambda v: sum(x * x for x in v))

    @property
    def scale(self) -> tuple[float, float, float]:
        return max(self.scales, key=lambda v: sum(abs(x - 1.0) for x in v))

    def at(self, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        t = min(max(t, self.keys[0]), self.keys[-1])
        i = min(max(int(np.searchsorted(self.keys, t, side="right")) - 1, 0), len(self.keys) - 2)
        u = EASES[self.ease]((t - self.keys[i]) / (self.keys[i + 1] - self.keys[i]))
        (axis, a), (other, b) = self.turns[i], self.turns[i + 1]
        if not a or not b or np.allclose(axis, other):  # about one axis a turn may go all the way round
            turn = quat_about(axis if a else other, a + (b - a) * u)
        else:
            turn = quat_blend(quat_about(axis, a), quat_about(other, b), u)
        slide, scale = (np.asarray(v[i]) + (np.asarray(v[i + 1]) - np.asarray(v[i])) * u for v in (self.slides, self.scales))
        return turn, slide, scale

    def times(self) -> np.ndarray:
        out = [np.array(self.keys)]
        for i, (a, b) in enumerate(zip(self.keys, self.keys[1:])):
            steps = math.ceil(abs(self.turns[i + 1][1] - self.turns[i][1]) / MAX_TURN)
            if self.ease != "even":
                steps = max(steps, min(math.ceil((b - a) * KEYS_PER_SECOND), 120))
            out.append(np.linspace(a, b, max(steps, 1) + 1))
        return np.unique(np.concatenate(out))


def quat_blend(a: np.ndarray, b: np.ndarray, u: float) -> np.ndarray:
    """The turn between two turns, at an even speed and the short way round."""
    dot = float(a @ b)
    b, dot = (-b, -dot) if dot < 0.0 else (b, dot)
    angle = math.acos(min(dot, 1.0))
    if angle < 1e-5:
        return a
    return (math.sin((1.0 - u) * angle) * a + math.sin(u * angle) * b) / math.sin(angle)


@dataclass(frozen=True)
class Skin:
    """A part that bends smoothly with several joints."""

    joints: tuple[str, ...]
    soft: float = 1.0


def skin_weights(points: np.ndarray, pivots: dict[str, np.ndarray], parents: dict[str, str | None], soft: float) -> np.ndarray:
    """How much every joint pulls on every point, `(points, joints)`: at most four each, and always 1 in total.

    A joint owns the bone from its pivot to the next joints. Where two bones are about equally near, they share.
    """
    names = list(pivots)
    bones: list[tuple[int, np.ndarray, np.ndarray]] = []
    for i, name in enumerate(names):
        ends = [pivots[n] for n in names if parents[n] == name]
        if not ends:  # the last bone goes on in the direction of the one before it, as far as the part reaches
            before = pivots.get(parents[name] or "")
            way = pivots[name] - before if before is not None else np.zeros(3)
            size = float(np.linalg.norm(way))
            reach = max(float(((points - pivots[name]) @ way).max()) / size, 0.0) if size > 1e-9 else 0.0
            ends = [pivots[name] + way / size * reach] if reach else [pivots[name]]
        bones += [(i, pivots[name], end) for end in ends]
    far = np.full((len(points), len(names)), np.inf)
    lengths = []
    for i, a, b in bones:
        way = b - a
        size = float(way @ way)
        lengths.append(math.sqrt(size))
        u = np.clip((points - a) @ way / size, 0.0, 1.0)[:, None] if size > 1e-18 else np.zeros((len(points), 1))
        far[:, i] = np.minimum(far[:, i], np.linalg.norm(points - a - u * way, axis=1))
    blend = max(0.5 * soft * float(np.mean([x for x in lengths if x > 1e-9] or [1e-3])), 1e-9)
    pull = np.exp(-(((far - far.min(axis=1, keepdims=True)) / blend) ** 2))
    if len(names) > 4:
        pull[pull < np.partition(pull, -4, axis=1)[:, -4:-3]] = 0.0
        extra = np.count_nonzero(pull, axis=1) > 4  # exact ties
        if extra.any():
            order = np.argsort(-pull[extra], axis=1, kind="stable")
            rows = pull[extra]
            np.put_along_axis(rows, order[:, 4:], 0.0, axis=1)
            pull[extra] = rows
    pull[pull < 1e-3] = 0.0
    return pull / pull.sum(axis=1, keepdims=True)


def bend(points: np.ndarray, weights: np.ndarray, matrices: np.ndarray) -> np.ndarray:
    """Points moved by a weighted mix of joint matrices `(joints, 4, 4)`."""
    mixed = np.einsum("vj,jab->vab", weights, matrices[:, :3])
    return np.einsum("vab,vb->va", mixed[:, :, :3], points) + mixed[:, :, 3]
