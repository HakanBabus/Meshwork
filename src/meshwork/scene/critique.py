"""Craft critic: measures the habits that make procedural models look like toys, and scores the scene out of 100."""

from __future__ import annotations

import fnmatch
import math
from dataclasses import dataclass, field

import numpy as np

from ..core.mesh import MeshData
from ..core.topology import components
from ..materials.pbr import Material
from .scene import Scene

PASS_SCORE = 80
_CAPS = {"RAW_BOX": 30, "FACETED": 25, "DETAIL": 30, "MATERIALS": 12, "TEXTURE_SCALE": 16, "Z_FIGHT": 24}
RULES = tuple(_CAPS)


@dataclass
class CraftNote:
    rule: str
    part: str
    points: int
    message: str


@dataclass
class CraftReport:
    score: int
    notes: list[CraftNote] = field(default_factory=list)
    tiers: tuple[int, int, int] = (0, 0, 0)  # large, medium, small forms
    waived: int = 0

    @property
    def passed(self) -> bool:
        return self.score >= PASS_SCORE

    def to_text(self, limit: int = 6) -> str:
        head = f"CRAFT {self.score}/100 [{'PASS' if self.passed else 'FAIL'}] forms large/medium/small={'/'.join(map(str, self.tiers))}"
        if self.waived:
            head += f" waived={self.waived}"
        lines = [head] + [f"  -{n.points} {n.rule} {n.part}: {n.message}" for n in self.notes[:limit]]
        if len(self.notes) > limit:
            lines.append(f"  ... {len(self.notes) - limit} more")
        return "\n".join(lines)


@dataclass
class _Shape:
    raw_box: bool
    coarse_facets: int
    worst_angle: float
    shell_sizes: np.ndarray


def _analyse(mesh: MeshData, scale: float, diag: float) -> _Shape:
    v = mesh.vertices * scale
    f = mesh.faces
    q = np.round(v / max(diag, 1e-9) * 1e7).astype(np.int64)
    uniq, vid = np.unique(q, axis=0, return_inverse=True)
    f = vid.reshape(-1)[f]
    p = np.zeros((len(uniq), 3))
    p[vid.reshape(-1)] = v

    label = components(len(p), f[:, [0, 1]].ravel(), f[:, [1, 2]].ravel())
    n_shells = int(label.max()) + 1
    lo = np.full((n_shells, 3), np.inf)
    hi = np.full((n_shells, 3), -np.inf)
    np.minimum.at(lo, label, p)
    np.maximum.at(hi, label, p)
    sizes = np.linalg.norm(hi - lo, axis=1)

    cross = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
    area2 = np.linalg.norm(cross, axis=1)
    normal = cross / np.maximum(area2, 1e-20)[:, None]
    a, b = f.ravel(), f[:, [1, 2, 0]].ravel()
    key = np.minimum(a, b).astype(np.int64) * len(p) + np.maximum(a, b)
    order = np.argsort(key, kind="stable")
    ks = key[order]
    start = np.nonzero(np.concatenate([[True], ks[1:] != ks[:-1]]))[0]
    pair = start[np.diff(np.append(start, len(ks))) == 2]
    e0, e1 = order[pair], order[pair + 1]
    cos = np.clip(np.einsum("ij,ij->i", normal[e0 // 3], normal[e1 // 3]), -1.0, 1.0)
    angle = np.degrees(np.arccos(cos))
    length = np.linalg.norm(p[a[e0]] - p[b[e0]], axis=1)
    width = np.minimum(area2[e0 // 3], area2[e1 // 3]) / np.maximum(length, 1e-12)
    coarse = (angle > 14.0) & (angle < 50.0) & (width > 0.012 * diag) & (length > 0.012 * diag)

    corners = int(np.sum(np.abs(angle - 90.0) < 0.5))
    raw_box = n_shells == 1 and len(f) == 12 and corners == 12
    return _Shape(raw_box, int(coarse.sum()), float(angle[coarse].max()) if coarse.any() else 0.0, sizes)


Faces = tuple[np.ndarray, np.ndarray, np.ndarray]  # triangles, unit normals, areas


def _faces_by_area(mesh: MeshData) -> Faces:
    tri = mesh.vertices[mesh.faces]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    twice = np.linalg.norm(cross, axis=1)
    order = np.argsort(-twice, kind="stable")
    order = order[twice[order] > 0.0]
    return tri[order], cross[order] / twice[order, None], twice[order] / 2.0


def _near(faces: Faces, lo: np.ndarray, hi: np.ndarray, limit: int) -> Faces:
    """The biggest faces that touch a box."""
    tri = faces[0]
    keep = np.nonzero(np.all((tri.min(axis=1) <= hi) & (tri.max(axis=1) >= lo), axis=1))[0][:limit]
    return tri[keep], faces[1][keep], faces[2][keep]


def _shared_surface(a: Faces, b: Faces, lo: np.ndarray, hi: np.ndarray, tol: float) -> tuple[np.ndarray, np.ndarray]:
    """Which samples of `a` lie on a face of `b` in the same plane, facing the same way; and the area per sample."""
    ta, na, area = _near(a, lo, hi, 600)
    tb, nb, _ = _near(b, lo, hi, 3000)
    hit = np.zeros((len(ta), 4), dtype=bool)
    if not len(ta) or not len(tb):
        return hit, area / 4.0
    offset = np.einsum("ij,ij->i", tb[:, 0], nb)
    center = ta.mean(axis=1)
    i, j = np.nonzero((na @ nb.T > 0.9999) & (np.abs(center @ nb.T - offset) < tol))
    for k in range(4):  # the centre, then a point towards each corner
        p = center[i] if k == 0 else center[i] * 0.4 + ta[i, k - 1] * 0.6
        t, n = tb[j], nb[j]
        inside = np.abs(np.einsum("ij,ij->i", p - t[:, 0], n)) < tol
        for e in range(3):
            inside &= np.einsum("ij,ij->i", np.cross(t[:, (e + 1) % 3] - t[:, e], p - t[:, e]), n) >= 0.0
        np.logical_or.at(hit[:, k], i, inside)
    return hit, area / 4.0


def _flicker_notes(scene: Scene, diag: float) -> list[CraftNote]:
    """Two materials in one plane flicker in every real-time engine."""
    parts = [(n, p, p.world_mesh()) for n, p in scene.parts.items() if p.mesh.triangle_count]
    if len(parts) < 2:
        return []
    tol = 2e-5 * diag
    lo = np.array([m.bounds[0] for _, _, m in parts]) - tol
    hi = np.array([m.bounds[1] for _, _, m in parts]) + tol
    touch = np.all((lo[:, None] <= hi[None]) & (lo[None] <= hi[:, None]), axis=2)
    cache: dict[int, Faces] = {}

    def faces_of(k: int) -> Faces:
        if k not in cache:
            cache[k] = _faces_by_area(parts[k][2])
        return cache[k]

    notes = []
    for i, j in zip(*np.nonzero(np.triu(touch, 1))):
        (na, pa, _), (nb, pb, _) = parts[i], parts[j]
        if pa.material is pb.material or pa.material.name == pb.material.name:
            continue
        box = np.maximum(lo[i], lo[j]), np.minimum(hi[i], hi[j])
        area = 0.0
        for one, two in ((i, j), (j, i)):
            hit, size = _shared_surface(faces_of(one), faces_of(two), *box, tol)
            if hit.any():
                for k in np.nonzero(touch[i] & touch[j])[0]:  # a third part pressed against the spot hides it
                    if k not in (i, j):
                        tri, normal, a = faces_of(k)
                        hit &= ~_shared_surface(faces_of(one), (tri[:, ::-1], -normal, a), *box, tol)[0]
            area = max(area, float((hit * size[:, None]).sum()))
        if area > (0.012 * diag) ** 2:
            notes.append(CraftNote("Z_FIGHT", f"{na}+{nb}", 8, f"{area * 1e4:.3g} cm2 of coplanar faces will flicker. Move one part out by a millimetre or more."))
    return notes


def critique_scene(scene: Scene, waive: dict[str, str] | None = None) -> CraftReport:
    """Score silhouettes, edge treatment, detail distribution, and materials.

    `waive` maps `"RULE:part_glob"` to a reason, for choices that are deliberate (a brick really is a box).
    """
    lo, hi = scene.bounds()
    diag = max(float(np.linalg.norm(hi - lo)), 1e-6)
    items: list[tuple[str, MeshData, Material, float, int]] = []
    for name, part in scene.parts.items():
        if part.mesh.triangle_count and not part.tags & {"terrain", "water"}:
            items.append((name, part.mesh, part.material, abs(float(np.linalg.det(part.transform[:3, :3]))) ** (1 / 3), 1))
    for name, grp in scene.instances.items():
        if grp.transforms:
            scale = abs(float(np.linalg.det(grp.transforms[0][:3, :3]))) ** (1 / 3)
            items += [(f"{name}:{pc.suffix}", pc.mesh, pc.material, scale, len(grp.transforms)) for pc in grp.pieces if pc.mesh.triangle_count]

    notes: list[CraftNote] = []
    tiers = [0, 0, 0]
    coarse: set[str] = set()  # canvases already reported
    for name, mesh, mat, scale, copies in items:
        shape = _analyse(mesh, scale, diag)
        size = mesh.size * scale
        longest = float(size.max())
        rel = shape.shell_sizes / diag
        for i, count in enumerate((np.sum(rel > 0.35), np.sum((rel > 0.07) & (rel <= 0.35)), np.sum(rel <= 0.07))):
            tiers[i] += int(count) * copies
        if shape.raw_box and longest > 0.04 * diag and float(size.min()) > 0.03 * longest:
            notes.append(CraftNote("RAW_BOX", name, 6, "plain cube with razor edges. Add bevel=, or shape it with extrude/loft."))
        if shape.coarse_facets >= 6:
            notes.append(CraftNote("FACETED", name, 5, f"visible {shape.worst_angle:.0f} deg facets on a curve. Raise segments/samples."))
        if mat.procedural and mesh.uv_mode == "box" and mat.procedural != "terrain_detail":
            period = 1.0 / max(max(mat.uv_tiling) * mesh.uv_scale / max(scale, 1e-9), 1e-9)
            if period > 4.0 * longest and longest > 0.03 * diag:
                want = 1.0 / max(1.5 * longest, 1e-6)
                notes.append(CraftNote("TEXTURE_SCALE", name, 4, f"texture repeats every {period:.2g} m on a {longest:.2g} m part. Use tiling=({want:.0f}, {want:.0f})."))
            elif period < longest / 80.0:
                notes.append(CraftNote("TEXTURE_SCALE", name, 4, f"texture repeats {longest / period:.0f} times and turns to noise. Lower tiling."))

        if mat.custom_textures is not None and mat.name not in coarse and mesh.uv_mode in ("box", "planar_y"):
            rows, cols = mat.custom_textures[0].shape[:2]
            real = (1.0 / max(mesh.uv_scale, 1e-9) * scale,) * 2 if mesh.uv_mode == "box" else (size[0] / mesh.uv_scale, size[2] / mesh.uv_scale)
            pixel = max(real[0] / mat.uv_tiling[0] / cols, real[1] / mat.uv_tiling[1] / rows)
            if pixel > diag / 1100.0 and longest > 0.15 * diag and np.ptp(mat.custom_textures[0].reshape(-1, 3), axis=0).max() > 24:
                coarse.add(mat.name)
                how = "One canvas covers 1 x 1 m here, whatever its shape. " if mesh.uv_mode == "box" else ""
                notes.append(CraftNote("TEXTURE_SCALE", name, 6, f"canvas '{mat.name}': its pixels are {pixel * 1000:.2g} mm wide and will show as blocks. {how}Use a larger canvas, or a built-in finish such as mat_worn or mat_wood."))

    medium_gap, small_gap = max(4 - tiers[1], 0), max(12 - tiers[2], 0)
    if medium_gap:
        notes.append(CraftNote("DETAIL", "<scene>", min(4 * medium_gap, 14), f"only {tiers[1]} medium forms (7-35% of size); want 4+. Add structure: ribs, frames, panels, brackets."))
    if small_gap:
        notes.append(CraftNote("DETAIL", "<scene>", min(math.ceil(1.4 * small_gap), 16), f"only {tiers[2]} small forms (<7% of size); want 12+. Add fasteners, seams, labels, vents, controls."))
    distinct = {(m.procedural, m.base_color, round(m.metallic, 1), round(m.roughness, 1), m.name) for _, _, m, _, _ in items}
    if len(distinct) < 3:
        notes.append(CraftNote("MATERIALS", "<scene>", 6 * (3 - len(distinct)), f"{len(distinct)} material(s). Real objects mix at least three finishes."))

    notes += _flicker_notes(scene, diag)
    waive = waive or {}
    kept = [n for n in notes if not any(fnmatch.fnmatch(f"{n.rule}:{n.part}", pattern) for pattern in waive)]
    lost = sum(min(sum(n.points for n in kept if n.rule == rule), cap) for rule, cap in _CAPS.items())
    kept.sort(key=lambda n: -n.points)
    return CraftReport(max(100 - lost, 0), kept, (tiers[0], tiers[1], tiers[2]), len(notes) - len(kept))
