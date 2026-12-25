"""Plays every animation clip and finds what a still model cannot show: a part that cuts into another, or comes off its support."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .contact import Solid, gap
from .scene import Scene

FINEST = 7.5  # degrees between two checked poses
MAX_POSES = 48


def _pose_times(scene: Scene, clip: str, length: float) -> np.ndarray:
    turn = max((m.pace * length for mv in scene.moving.values() for m in mv.moves if m.clip == clip), default=0.0)
    return np.linspace(0.0, length, min(max(math.ceil(turn / FINEST), 16), MAX_POSES) + 1)[1:]


def _depth(a: Solid, b: Solid) -> float:
    """How thick the shared volume of two solids is. A long shallow seat counts as shallow."""
    shared = a.manifold ^ b.manifold
    if shared.is_empty():
        return 0.0
    return 2.0 * abs(shared.volume()) / max(shared.surface_area(), 1e-12)


def _boxes(lo: np.ndarray, hi: np.ndarray, m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Boxes around moved boxes."""
    mid, half = (lo + hi) / 2 @ m[:3, :3].T + m[:3, 3], (hi - lo) / 2 @ np.abs(m[:3, :3]).T
    return mid - half, mid + half


def check_motion(scene: Scene, names: list[str], solids: list[Solid], copy_of: list[int], boxes: np.ndarray, tol: float) -> list[tuple[str, str, str, str]]:
    """`(code, part, message, suggestion)` for every clip that goes wrong. The arguments describe the scene at rest."""
    owner = scene.mover_of()
    label = np.array([owner.get(n, "") for n in names])
    tags = [scene.parts[n].tags if c < 0 else scene.instances[n].tags for n, c in zip(names, copy_of)]
    soft = np.array([bool(t & {"water", "floating_ok"}) for t in tags])
    lo, hi = boxes[:, 0], boxes[:, 1]
    skinned = {i: n for i, (n, c) in enumerate(zip(names, copy_of)) if c < 0 and n in scene.skins}
    bent: dict[int, Solid] = {}  # skinned parts in the pose at hand
    rest: dict[int, Solid] = {}
    depth_at_rest: dict[tuple[int, int], float] = {}

    def solid(i: int) -> Solid:
        if i not in rest:
            rest[i] = solids[i] if copy_of[i] < 0 else solids[i].placed(np.asarray(scene.instances[names[i]].transforms[copy_of[i]]))
        return rest[i]

    def declared(i: int, j: int) -> bool:
        a, b = scene.parts.get(names[i]), scene.parts.get(names[j])
        return bool(a and names[j] in a.allow_overlap_with or b and names[i] in b.allow_overlap_with)

    out: list[tuple[str, str, str, str]] = []
    for clip, length in scene.clips().items():
        active = [n for n, mv in scene.moving.items() if any(m.clip == clip for m in mv.moves)]
        # Parts that fly in to assemble start in the air and may pass through things on purpose.
        flying = {n for n in scene.moving if any(m.clip == clip and m.arrive for c in scene.carriers(n) for m in scene.moving[c].moves)}
        active = [n for n in active if n not in flying]
        if not active:
            continue
        in_flight = np.array([n in flying for n in label.tolist()])
        worst: dict[tuple[str, str, str], tuple[float, float]] = {}
        # What an active group rests on: things outside it, and outside whatever it carries.
        support: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for g in active:
            inside = np.array([bool(n) and g in scene.carriers(n) for n in label.tolist()])
            own, others = np.nonzero(inside)[0], np.nonzero(~inside)[0]
            if len(own) and len(others) and not soft[own].any():
                support[g] = (own, others)
        free: dict[str, float] = {}

        def touches(own: np.ndarray, others: np.ndarray, pose: dict[str, np.ndarray], plo: np.ndarray, phi: np.ndarray) -> bool:
            for i in own.tolist():
                for j in others[np.all((plo[others] <= phi[i] + tol) & (phi[others] >= plo[i] - tol), axis=1)].tolist():
                    if i in skinned or j in skinned:
                        a, b = (bent[k] if k in bent else solid(k).placed(pose[label[k]]) for k in (i, j))
                    else:  # measured in the frame of `j`, so only one of the two has to be moved
                        a, b = solid(i).placed(np.linalg.inv(pose[label[j]]) @ pose[label[i]]), solid(j)
                    if gap(a, b, 1.5 * tol) <= 1.5 * tol:
                        return True
            return False

        def shape(pose: dict[str, np.ndarray], plo: np.ndarray, phi: np.ndarray) -> None:
            for i, n in skinned.items():
                mesh = scene.bent_mesh(n, pose)
                bent[i] = Solid(mesh.vertices, mesh.faces)
                plo[i], phi[i] = mesh.bounds

        still = {"": np.eye(4), **{n: np.eye(4) for n in scene.moving}}
        if skinned:
            shape(still, lo.copy(), hi.copy())
        support = {g: v for g, v in support.items() if touches(*v, still, lo, hi)}
        for t in _pose_times(scene, clip, length).tolist():
            pose = {"": np.eye(4), **scene.pose_matrices({clip: t})}
            plo, phi = lo.copy(), hi.copy()
            for n in scene.moving:
                mine = label == n
                plo[mine], phi[mine] = _boxes(lo[mine], hi[mine], pose[n])
            if skinned:
                shape(pose, plo, phi)
            for i in np.nonzero((label != "") & ~in_flight)[0].tolist():
                near = np.all((plo <= phi[i] - tol) & (phi >= plo[i] + tol), axis=1) & (label != label[i]) & ~in_flight
                for j in np.nonzero(near)[0].tolist():
                    if j in skinned or (label[j] and j < i) or tags[j] & {"water"} or tags[i] & {"water"} or declared(i, j):
                        continue
                    way = np.linalg.inv(pose[label[j]]) @ pose[label[i]]
                    if np.allclose(way, np.eye(4), atol=1e-9) or solid(i).manifold is None or solid(j).manifold is None:
                        continue
                    deep = _depth(solid(i).placed(way), solid(j))
                    if deep <= tol:
                        continue
                    if (i, j) not in depth_at_rest:
                        depth_at_rest[i, j] = _depth(solid(i), solid(j))
                    deep -= depth_at_rest[i, j]
                    key = (label[i], names[i], names[j])
                    if deep > max(tol, worst.get(key, (0.0, 0.0))[0]):
                        worst[key] = (deep, t)
            for g, (own, others) in support.items():
                if g not in free and not touches(own, others, pose, plo, phi):
                    free[g] = t
        by_group: dict[str, list[Any]] = {}
        for (g, a, b), (deep, t) in worst.items():
            by_group.setdefault(g, []).append((deep, a, b, t))
        for g, hits in by_group.items():
            deep, a, b, t = max(hits)
            more = f" {len(hits) - 1} more pairs of this group also collide." if len(hits) > 1 else ""
            out.append(
                (
                    "MOTION_HIT",
                    a,
                    f"In clip '{clip}' it cuts {deep:.4f}m into '{b}' at {t:.2f}s.{more}",
                    f"Move the pivot of '{g}', change its travel, or make room. If it is meant to, scene.allow_overlap('{a}', '{b}').",
                )
            )
        for g, t in free.items():
            out.append(("MOTION_LOOSE", g, f"In clip '{clip}' it no longer touches anything from {t:.2f}s on.", "Put the pivot on the hinge or shorten the slide, or tag its parts 'floating_ok' if it is meant to leave."))
    return out
