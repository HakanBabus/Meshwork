"""Token-minimal spatial & geometric auditor: contact graph, floating/clipping/manifold/proportion checks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..core.mesh import MeshData
from ..core.topology import LazyModule, face_shells, inside, surface_distance
from .clearance import check_motion
from .contact import Groups, Solid, box_pairs, gap
from .scene import InstanceGroup, Part, Scene

shapely = LazyModule("shapely")
MAX_PIECES = 2000  # parts with more separate pieces than this are foliage or gravel


@dataclass
class AuditIssue:
    severity: str  # "ERROR" | "WARN" | "INFO"
    code: str  # "FLOATING" | "UNINTENDED_OVERLAP" | "NEAR_GAP" | "NON_MANIFOLD" | "DEGENERATE" | "GROUNDING"
    part: str
    message: str
    suggestion: str = ""


@dataclass
class ContactEdge:
    part_a: str
    part_b: str
    relation: str  # "ATTACHED" | "CONTACT" | "NEAR_GAP" | "OVERLAPPING"
    distance_m: float
    declared_overlap: bool


@dataclass
class AuditReport:
    scene_name: str
    part_count: int
    instance_group_count: int
    total_triangles: int
    dims_whd: tuple[float, float, float]
    min_y: float
    watertight_parts: int
    open_edges: int = 0
    non_manifold_edges: int = 0
    inverted_edges: int = 0
    zero_area_tris: int = 0
    issues: list[AuditIssue] = field(default_factory=list)
    contacts: list[ContactEdge] = field(default_factory=list)

    @property
    def error_count(self) -> int:
        return sum(1 for i in self.issues if i.severity == "ERROR")

    @property
    def warning_count(self) -> int:
        return sum(1 for i in self.issues if i.severity == "WARN")

    @property
    def passed(self) -> bool:
        return self.error_count == 0 and self.warning_count == 0

    def to_compact_text(self, include_contacts: bool = False) -> str:
        """Dense, token-efficient diagnostic output (~100-250 tokens) including Meshy/STL mesh health metrics."""
        status = "PASS" if self.passed else ("FAIL" if self.error_count > 0 else "WARN")
        w, h, d = self.dims_whd
        lines = [
            f"AUDIT [{status}] '{self.scene_name}' | errors={self.error_count} warnings={self.warning_count} | "
            f"parts={self.part_count} inst_groups={self.instance_group_count} tris={self.total_triangles:,} | "
            f"dims={w:.3f}x{h:.3f}x{d:.3f}m | min_y={self.min_y:.4f}m | watertight={self.watertight_parts}/{self.part_count} | "
            f"mesh_health(open={self.open_edges}, nm={self.non_manifold_edges}, inv={self.inverted_edges}, zero_area={self.zero_area_tris})"
        ]
        if self.issues:
            for iss in sorted(self.issues, key=lambda i: ("ERROR", "WARN", "INFO").index(i.severity))[:12]:
                sug = f" -> {iss.suggestion}" if iss.suggestion else ""
                lines.append(f"  [{iss.severity}] {iss.code} ({iss.part}): {iss.message}{sug}")
            if len(self.issues) > 12:
                lines.append(f"  ... {len(self.issues) - 12} more. Fix these first.")
        else:
            lines.append("  No audit issues found.")

        if include_contacts and self.contacts:
            lines.append("  CONTACTS:")
            for c in self.contacts[:30]:
                lines.append(f"    {c.part_a} <-> {c.part_b}: {c.relation} (dist={c.distance_m:.4f}m)")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": "PASS" if self.passed else ("FAIL" if self.error_count > 0 else "WARN"),
            "scene": self.scene_name,
            "errors": self.error_count,
            "warnings": self.warning_count,
            "parts": self.part_count,
            "instance_groups": self.instance_group_count,
            "triangles": self.total_triangles,
            "dims_whd_m": [round(x, 4) for x in self.dims_whd],
            "min_y": round(self.min_y, 4),
            "watertight_parts": self.watertight_parts,
            "open_edges": self.open_edges,
            "non_manifold_edges": self.non_manifold_edges,
            "inverted_edges": self.inverted_edges,
            "zero_area_tris": self.zero_area_tris,
            "issues": [
                {"severity": i.severity, "code": i.code, "part": i.part, "message": i.message, "suggestion": i.suggestion}
                for i in self.issues
            ],
            "contacts": [
                {"a": c.part_a, "b": c.part_b, "relation": c.relation, "distance_m": round(c.distance_m, 5)}
                for c in self.contacts
            ],
        }


def _sample_surface_points(part: Part, count: int = 256) -> np.ndarray:
    """Points spread evenly just under the surface, so faces that only touch do not count as overlap."""
    wm = part.world_mesh()
    tri = wm.vertices[wm.faces]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    size = np.linalg.norm(normal, axis=1)
    area = np.cumsum(size)
    skin = 1e-5 * float(np.linalg.norm(np.ptp(wm.vertices, axis=0)))
    k = np.minimum(np.searchsorted(area, (np.arange(count) + 0.5) / count * area[-1]), len(tri) - 1)
    u, v = (np.arange(count) * 0.7548776662) % 1.0, (np.arange(count) * 0.5698402910) % 1.0
    fold = u + v > 1.0
    u, v = np.where(fold, 1.0 - u, u)[:, None], np.where(fold, 1.0 - v, v)[:, None]
    return tri[k, 0] + u * (tri[k, 1] - tri[k, 0]) + v * (tri[k, 2] - tri[k, 0]) - skin * normal[k] / np.maximum(size[k], 1e-30)[:, None]


def _aabb_overlap_ratio(a0: np.ndarray, a1: np.ndarray, b0: np.ndarray, b1: np.ndarray) -> tuple[float, float]:
    """Return (overlap_depth_min_axis, overlap_vol_ratio_of_smaller_box)."""
    ov = np.maximum(0.0, np.minimum(a1, b1) - np.maximum(a0, b0))
    if np.any(ov <= 0.0):
        return 0.0, 0.0
    ov_vol = float(ov[0] * ov[1] * ov[2])
    va = float(np.prod(np.maximum(a1 - a0, 1e-6)))
    vb = float(np.prod(np.maximum(b1 - b0, 1e-6)))
    return float(np.min(ov)), ov_vol / max(min(va, vb), 1e-9)


def _has_interior_overlap(points: np.ndarray, target: Solid, target_bounds: tuple[np.ndarray, np.ndarray]) -> bool:
    bmin, bmax = target_bounds
    candidates = points[np.all((points > bmin) & (points < bmax), axis=1)]
    threshold = 0.18 * len(points)
    return len(candidates) > threshold and np.count_nonzero(inside(candidates, target.vertices, target.faces)) > threshold


def _instance_boxes(group: InstanceGroup, solid: Solid) -> tuple[np.ndarray, np.ndarray]:
    """Tight world box of every instance."""
    m = np.asarray(group.transforms, dtype=np.float64)
    lo, hi = np.empty((len(m), 3)), np.empty((len(m), 3))
    step = max(3_000_000 // len(solid.vertices), 1)
    for i in range(0, len(m), step):
        v = solid.vertices @ m[i : i + step, :3, :3].transpose(0, 2, 1) + m[i : i + step, None, :3, 3]
        lo[i : i + step], hi[i : i + step] = v.min(axis=1), v.max(axis=1)
    return lo, hi


def _extremes(solid: Solid) -> np.ndarray:
    """The outermost corners in 26 directions."""
    v = solid.vertices
    directions = np.array([[x, y, z] for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if x or y or z])
    return v[np.unique(np.argmax(v @ directions.T, axis=0))]


def _buried(group: InstanceGroup, solid: Solid, lo: np.ndarray, hi: np.ndarray, parts: list[tuple[str, Solid, np.ndarray, np.ndarray]]) -> dict[str, int]:
    """How many instances sit completely inside an opaque part, where nobody can see them."""
    ends = _extremes(solid)
    out = {}
    for name, host, h0, h1 in parts:
        held = np.nonzero(np.all((lo > h0) & (hi < h1), axis=1))[0]
        if len(held):
            held = held[inside((lo[held] + hi[held]) / 2, host.vertices, host.faces)]
        if len(held):
            m = np.asarray(group.transforms)[held]
            pts = ends @ m[:, :3, :3].transpose(0, 2, 1) + m[:, None, :3, 3]
            count = int(inside(pts.reshape(-1, 3), host.vertices, host.faces).reshape(len(held), -1).all(axis=1).sum())
            if count:
                out[name] = count
    return out


def audit_scene(
    scene: Scene,
    contact_tol: float | None = None,
    near_gap_tol: float | None = None,
    check_grounding: bool = False,
) -> AuditReport:
    """Check every mesh, then prove that every part and every instance is held up by something it really touches.

    `contact_tol` is the largest gap that still counts as contact: 0.2% of the scene, never more than 5 mm.
    Tag things that are meant to hover with `floating_ok`.
    """
    bmin, bmax = scene.bounds()
    dims = bmax - bmin
    scene_scale = max(float(np.linalg.norm(dims)), 1e-4)

    c_tol = min(0.002 * scene_scale, 0.005) if contact_tol is None else float(contact_tol)
    g_tol = min(0.045 * scene_scale, 0.05) if near_gap_tol is None else float(near_gap_tol)

    issues: list[AuditIssue] = []
    contacts: list[ContactEdge] = []
    watertight_count = 0
    mesh_health = dict.fromkeys(("open_edges", "non_manifold_edges", "inverted_edges", "zero_area_tris"), 0)
    checks = (
        ("non_manifold_edges", "NON_MANIFOLD_EDGES", "non-manifold edges", "Call mesh.repair(force_manifold=True)."),
        ("inverted_edges", "INVERTED_NORMALS", "edges with inconsistent winding", "Call mesh.repair() to fix winding."),
        ("zero_area_tris", "ZERO_AREA_TRIS", "zero-area/degenerate triangles", "Call mesh.repair() or increase tiny bevel/pole clearance."),
        ("open_edges", "OPEN_EDGES", "open boundary edges", "Use decal_plate(), add thickness, or call mesh.repair()."),
    )

    def check_mesh(mesh: MeshData, name: str, tags: set[str]) -> dict[str, int | bool] | None:
        if mesh.triangle_count == 0 or mesh.vertex_count == 0:
            issues.append(AuditIssue("ERROR", "DEGENERATE", name, "Mesh has 0 triangles or vertices."))
            return None
        if not np.all(np.isfinite(mesh.vertices)) or np.abs(mesh.vertices).max() > np.finfo(np.float32).max:
            issues.append(AuditIssue("ERROR", "DEGENERATE", name, "Vertex coordinates must be finite in float32."))
            return None

        stats = mesh.topology_stats()
        for key, code, description, suggestion in checks:
            count = int(stats[key])
            if not count or (key == "open_edges" and tags.intersection(("open", "water"))):
                continue
            mesh_health[key] += count
            issues.append(AuditIssue("WARN", code, name, f"{count} {description} in float32 precision.", suggestion))
        return stats

    # Everything that needs support, parts first: its name, solid, box, tags, and instance number (-1 for a part).
    names: list[str] = []
    solids: list[Solid] = []
    copy_of: list[int] = []
    boxes: list[np.ndarray] = []
    pts_map: dict[int, np.ndarray] = {}

    for name, part in scene.parts.items():
        wm = part.world_mesh()
        stats = check_mesh(wm, name, part.tags)
        if stats is None:
            continue
        if stats["watertight"]:
            watertight_count += 1
        names.append(name)
        solids.append(Solid(wm.vertices, wm.faces))
        copy_of.append(-1)
        boxes.append(np.array(wm.bounds)[None])
    part_count = len(names)
    hosts = [
        (n, s, b[0, 0], b[0, 1])
        for n, s, b in zip(names, solids, boxes)
        if s.closed and scene.parts[n].material.transmission == 0.0 and scene.parts[n].material.base_color[3] >= 1.0
    ]

    for name, group in scene.instances.items():
        if not group.transforms:
            continue
        transforms = np.asarray(group.transforms, dtype=np.float32)
        finite = np.isfinite(transforms).all(axis=(1, 2))
        singular = np.linalg.slogdet(transforms[finite, :3, :3])[0] == 0
        invalid_count = np.count_nonzero(~finite) + np.count_nonzero(singular)
        if invalid_count:
            issues.append(AuditIssue("ERROR", "DEGENERATE", name, f"{invalid_count} non-finite or singular instance transforms in float32."))
        sound = [piece.mesh for piece in group.pieces if check_mesh(piece.mesh, f"{name}/{piece.suffix}", group.tags) is not None]
        if invalid_count or not sound:
            continue
        copies = len(transforms) - len(np.unique(np.round(transforms.reshape(len(transforms), -1) / max(c_tol, 1e-9)), axis=0))
        if copies:
            issues.append(AuditIssue("WARN", "DUPLICATE_INSTANCE", name, f"{copies} instances sit exactly on top of another one.", "Remove the repeated transforms."))
        start = np.cumsum([0, *(m.vertex_count for m in sound[:-1])])
        template = Solid(np.vstack([m.vertices for m in sound]), np.vstack([m.faces + o for m, o in zip(sound, start)]))
        lo, hi = _instance_boxes(group, template)
        if hidden := _buried(group, template, lo, hi, hosts):
            count = sum(hidden.values())
            where = ", ".join(f"'{host}' ({n})" for host, n in sorted(hidden.items(), key=lambda kv: -kv[1])[:4])
            level = "WARN" if count > 0.05 * len(lo) else "INFO"
            issues.append(AuditIssue(level, "BURIED", name, f"{count} of {len(lo)} instances are completely inside {where} and cannot be seen.", "Move them to the surface or remove them."))
        names += [name] * len(lo)
        solids += [template] * len(lo)
        copy_of += range(len(lo))
        boxes.append(np.stack([lo, hi], axis=1))

    total_triangles = scene.total_triangles()
    if not total_triangles:
        issues.append(AuditIssue("ERROR", "EMPTY_SCENE", "<scene>", "Scene has no triangles."))

    if check_grounding and total_triangles > 0 and abs(float(bmin[1])) > 0.02 * scene_scale:
        issues.append(
            AuditIssue(
                "WARN",
                "GROUNDING",
                "<scene>",
                f"Scene lowest point is Y={bmin[1]:.4f}m instead of Y=0.0m.",
                "Call scene.ground_all(0.0).",
            )
        )

    if names:
        _check_support(scene, names, solids, copy_of, np.concatenate(boxes), part_count, pts_map, c_tol, g_tol, issues, contacts)
        _check_pieces(scene, names, solids, copy_of, np.concatenate(boxes), part_count, c_tol, issues)
        if scene.clips():
            issues += [AuditIssue("WARN", *found) for found in check_motion(scene, names, solids, copy_of, np.concatenate(boxes), c_tol)]

    return AuditReport(
        scene_name=scene.name,
        part_count=len(scene.parts),
        instance_group_count=len(scene.instances),
        total_triangles=total_triangles,
        dims_whd=(float(dims[0]), float(dims[1]), float(dims[2])),
        min_y=float(bmin[1]),
        watertight_parts=watertight_count,
        **mesh_health,
        issues=issues,
        contacts=contacts,
    )


def _check_support(
    scene: Scene,
    names: list[str],
    solids: list[Solid],
    copy_of: list[int],
    boxes: np.ndarray,
    part_count: int,
    pts_map: dict[int, np.ndarray],
    c_tol: float,
    g_tol: float,
    issues: list[AuditIssue],
    contacts: list[ContactEdge],
) -> None:
    """Join everything that touches, then report overlaps, small gaps, and whatever is left hanging in the air."""
    lo, hi = boxes[:, 0], boxes[:, 1]
    count = len(names)
    tags = [scene.parts[n].tags if c < 0 else scene.instances[n].tags for n, c in zip(names, copy_of)]
    volume = np.prod(hi - lo + c_tol, axis=1)
    deep = min(0.015 * float(np.linalg.norm(hi.max(axis=0) - lo.min(axis=0))), 0.05)  # shallower joints are normal construction

    def solid(i: int) -> Solid:
        return solids[i] if copy_of[i] < 0 else solids[i].placed(np.asarray(scene.instances[names[i]].transforms[copy_of[i]]))

    def points(i: int) -> np.ndarray:
        if i not in pts_map:
            pts_map[i] = _sample_surface_points(scene.parts[names[i]])
        return pts_map[i]

    def declared(i: int, j: int) -> bool:
        if copy_of[i] >= 0 or copy_of[j] >= 0:
            return True
        a, b = scene.parts[names[i]], scene.parts[names[j]]
        related = b.name in a.allow_overlap_with or a.name in b.allow_overlap_with or a.parent == b.name or b.parent == a.name
        return related or bool({"terrain", "water"} & (a.tags | b.tags))

    # The last number stands for the ground: whatever reaches the lowest level of a scene without terrain stands on it.
    groups = Groups(count + 1)
    if scene.terrain is None:
        for i in np.nonzero(lo[:, 1] <= lo[:, 1].min() + c_tol)[0]:
            groups.join(int(i), count)

    first, second = box_pairs(lo, hi, c_tol)
    keep = np.ones(len(first), dtype=bool)
    sure = np.zeros(len(first), dtype=bool)
    mixed = np.nonzero((first < part_count) & (second >= part_count))[0]
    owner = np.unique(names, return_inverse=True)[1]
    for i, g in np.unique(np.column_stack([first[mixed], owner[second[mixed]]]), axis=0).tolist():
        rows = mixed[(first[mixed] == i) & (owner[second[mixed]] == g)]
        ends = _extremes(solids[second[rows[0]]])
        m = np.asarray(scene.instances[names[second[rows[0]]]].transforms)[[copy_of[k] for k in second[rows]]]
        placed = ends @ m[:, :3, :3].transpose(0, 2, 1) + m[:, None, :3, 3]
        keep[rows], sure[rows] = _meet(solids[i], lo[second[rows]] - c_tol, hi[second[rows]] + c_tol, placed, c_tol)
    first, second, sure = first[keep], second[keep], sure[keep]
    kind = (first >= part_count).astype(int) + (second >= part_count)
    order = np.lexsort((volume[first] + volume[second], kind))
    for i, j, touching in zip(first[order].tolist(), second[order].tolist(), sure[order].tolist()):
        known = declared(i, j)
        if not known:
            depth, ratio = _aabb_overlap_ratio(lo[i], hi[i], lo[j], hi[j])
            if ratio > 0.12 and depth > deep and solids[i].closed and solids[j].closed:
                if _has_interior_overlap(points(i), solids[j], (lo[j], hi[j])) or _has_interior_overlap(points(j), solids[i], (lo[i], hi[i])):
                    groups.join(i, j)
                    contacts.append(ContactEdge(names[i], names[j], "OVERLAPPING", 0.0, False))
                    issues.append(
                        AuditIssue(
                            "WARN",
                            "UNINTENDED_OVERLAP",
                            f"{names[i]}+{names[j]}",
                            f"Substantial overlap (min axis={depth:.4f}m, vol_ratio={ratio:.2f}) not declared.",
                            f"Adjust offset/socket or call scene.allow_overlap('{names[i]}', '{names[j]}') if intentional.",
                        )
                    )
                    continue
        if groups.root(i) == groups.root(j):
            continue
        found = 0.0 if touching else gap(solid(i), solid(j), c_tol * 1.0001)
        if found <= c_tol * 1.0001:
            groups.join(i, j)
            if len(contacts) < 5000:
                contacts.append(ContactEdge(names[i], names[j], "ATTACHED" if known else "CONTACT", found, known))

    root = np.array([groups.root(i) for i in range(count)])
    labels = np.unique(root)
    if len(labels) < 2:
        return

    first, second = box_pairs(lo[:part_count], hi[:part_count], g_tol)
    apart = root[first] != root[second]
    near = []
    for i, j in zip(first[apart].tolist(), second[apart].tolist()):
        if not {"decorative", "floating_ok"} & (tags[i] | tags[j]):
            near.append((gap(solids[i], solids[j], g_tol), i, j))
    told: set[tuple[int, int]] = set()
    for distance, i, j in sorted(near):
        pair = (min(root[i], root[j]), max(root[i], root[j]))
        if distance < g_tol and pair not in told:
            told.add(pair)
            contacts.append(ContactEdge(names[i], names[j], "NEAR_GAP", distance, declared(i, j)))
            issues.append(
                AuditIssue("WARN", "NEAR_GAP", f"{names[i]}<->{names[j]}", f"Small gap of {distance:.4f}m between disconnected nearby parts.", f"Attach '{names[i]}' to '{names[j]}' via sockets.")
            )

    def rank(label: int) -> tuple[bool, float]:
        members = np.nonzero(root == label)[0]
        solid_ground = any(tags[i] & {"ground", "terrain"} for i in members.tolist())
        size = float(np.linalg.norm(hi[members].max(axis=0) - lo[members].min(axis=0)))
        return solid_ground, 3.0 * size if label == groups.root(count) else size  # what stands is the base, unless it is a mere crumb

    main = max(labels.tolist(), key=rank)
    loose_copies: dict[str, list[int]] = {}
    for label in labels.tolist():
        members = np.nonzero(root == label)[0]
        if label == main or any(tags[i] & {"floating_ok", "water"} for i in members.tolist()):
            continue
        held = members[members < part_count]
        if not len(held):
            for i in members.tolist():
                loose_copies.setdefault(names[i], []).append(i)
            continue
        lead = int(held[np.argmax(volume[held])])
        other, distance = _nearest(lead, members, lo, hi, solids, part_count)
        more = f" (with {len(members) - 1} attached to it)" if len(members) > 1 else ""
        issues.append(
            AuditIssue(
                "WARN",
                "FLOATING",
                names[lead],
                f"Touches nothing{more}. Nearest is '{names[other]}', {distance:.4f}m away.",
                f"Use scene.attach('{names[lead]}', ..., '{names[other]}', ...) or scene.seat_on('{names[lead]}'), or tag it 'floating_ok'.",
            )
        )
    for name, members in loose_copies.items():
        i = members[0]
        other, distance = _nearest(i, np.array(members), lo, hi, solids, part_count)
        at = ", ".join(f"{x:.3g}" for x in (lo[i] + hi[i]) / 2)
        issues.append(
            AuditIssue(
                "WARN",
                "FLOATING",
                name,
                f"{len(members)} of {scene.instances[name].instance_count} instances touch nothing. #{copy_of[i]} at ({at}) is {distance:.4f}m from '{names[other]}'.",
                "Correct those transforms, or add the group with tags={'floating_ok'}.",
            )
        )


def _check_pieces(
    scene: Scene,
    names: list[str],
    solids: list[Solid],
    copy_of: list[int],
    boxes: np.ndarray,
    part_count: int,
    c_tol: float,
    issues: list[AuditIssue],
) -> None:
    """Find pieces inside one combined part that touch neither the rest of it nor anything else."""
    lo, hi = boxes[:, 0], boxes[:, 1]
    ground = lo[:, 1].min() + c_tol if scene.terrain is None else -np.inf

    def look(i: int) -> None:
        whole = solids[i]
        if {"floating_ok", "decorative", "water", "terrain"} & scene.parts[names[i]].tags:
            return
        label = face_shells(whole.faces)
        count = int(label.max()) + 1
        if not 1 < count <= MAX_PIECES:
            return
        split = np.split(whole.faces[np.argsort(label, kind="stable")], np.cumsum(np.bincount(label))[:-1])
        start = np.concatenate([[0], np.cumsum(np.bincount(label))[:-1]])
        corners = whole.vertices[np.concatenate(split)]
        p_lo = np.minimum.reduceat(corners.min(axis=1), start)
        p_hi = np.maximum.reduceat(corners.max(axis=1), start)
        made: dict[int, Solid] = {}

        def piece(k: int) -> Solid:
            if k not in made:
                made[k] = whole.piece(split[k])
            return made[k]

        groups = Groups(count)
        for a, b in zip(*(x.tolist() for x in box_pairs(p_lo, p_hi, c_tol))):
            if groups.root(a) != groups.root(b) and gap(piece(a), piece(b), c_tol * 1.0001) <= c_tol * 1.0001:
                groups.join(a, b)
        root = np.array([groups.root(k) for k in range(count)])
        clusters = np.unique(root)
        if len(clusters) < 2:
            return

        near = np.nonzero(np.all((lo <= hi[i] + c_tol) & (hi >= lo[i] - c_tol), axis=1))[0]
        near = near[near != i]
        placed: dict[int, Solid] = {}

        def held(cluster: int) -> bool:
            members = np.nonzero(root == cluster)[0]
            if p_lo[members, 1].min() <= ground:
                return True
            for k in members.tolist():
                for j in near[np.all((lo[near] <= p_hi[k] + c_tol) & (hi[near] >= p_lo[k] - c_tol), axis=1)].tolist():
                    if j not in placed:
                        placed[j] = solids[j] if copy_of[j] < 0 else solids[j].placed(np.asarray(scene.instances[names[j]].transforms[copy_of[j]]))
                    if gap(piece(k), placed[j], c_tol * 1.0001) <= c_tol * 1.0001:
                        return True
            return False

        extent = [float(np.linalg.norm(p_hi[root == c].max(axis=0) - p_lo[root == c].min(axis=0))) for c in clusters]
        main = clusters[int(np.argmax(extent))]  # the part as a whole is checked elsewhere
        loose = [c for c in clusters.tolist() if c != main and not held(c)]
        if loose:
            members = root == loose[0]
            at = ", ".join(f"{x:.3g}" for x in (p_lo[members].min(axis=0) + p_hi[members].max(axis=0)) / 2)
            issues.append(
                AuditIssue(
                    "WARN",
                    "LOOSE_PIECE",
                    names[i],
                    f"{len(loose)} of its {len(clusters)} separate pieces touch nothing, the first at ({at}).",
                    "Move them until they touch, or tag the part 'floating_ok'.",
                )
            )

    for i in range(part_count):
        look(i)


def _meet(host: Solid, lo: np.ndarray, hi: np.ndarray, ends: np.ndarray, tol: float) -> tuple[np.ndarray, np.ndarray]:
    """For many copies next to one part: which could touch it at all, and which surely do.

    `lo` and `hi` are the boxes of the copies, `ends` (copies, points, 3) their outermost corners.
    """
    tri = host.vertices[host.faces]
    t0, t1 = tri.min(axis=1), tri.max(axis=1)
    tree = shapely.STRtree(shapely.box(t0[:, 0], t0[:, 2], t1[:, 0], t1[:, 2]))
    i, k = tree.query(shapely.box(lo[:, 0], lo[:, 2], hi[:, 0], hi[:, 2]))
    near = (t0[k, 1] <= hi[i, 1]) & (t1[k, 1] >= lo[i, 1])
    i, k = i[near], k[near]
    could = np.bincount(i, minlength=len(lo)) > 0
    sure = np.zeros(len(lo), dtype=bool)
    corner = tri[:, 0]
    normal = np.cross(tri[:, 1] - corner, tri[:, 2] - corner)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-30)
    for at in range(0, len(i), 20_000):
        a, b = i[at : at + 20_000], k[at : at + 20_000]
        p, n = ends[a], normal[b][:, None]
        ok = np.abs(np.einsum("ptj,ptj->pt", p - corner[b][:, None], np.broadcast_to(n, p.shape))) <= tol
        for e in range(3):  # above the face itself
            edge = (tri[b, (e + 1) % 3] - tri[b, e])[:, None]
            ok &= np.einsum("ptj,ptj->pt", np.cross(np.broadcast_to(edge, p.shape), p - tri[b, e][:, None]), np.broadcast_to(n, p.shape)) >= 0.0
        sure[a[ok.any(axis=1)]] = True
    if host.closed:  # a corner under the surface is contact too
        rest = np.nonzero(~sure)[0]
        held = inside(ends[rest].reshape(-1, 3), host.vertices, host.faces).reshape(len(rest), ends.shape[1]).any(axis=1)
        sure[rest[held]] = True
    return could | sure, sure


def _nearest(i: int, own: np.ndarray, lo: np.ndarray, hi: np.ndarray, solids: list[Solid], part_count: int) -> tuple[int, float]:
    """The closest thing outside `own`, and roughly how far away its surface is."""
    apart = np.linalg.norm(np.maximum(np.maximum(lo[i] - hi, lo - hi[i]), 0.0), axis=1)
    apart[own] = np.inf
    best = (int(np.argmin(apart)), float(apart.min()))
    corners = np.array([[x, y, z] for x in (0, 0.5, 1) for y in (0, 0.5, 1) for z in (0, 0.5, 1)])
    probe = solids[i].vertices[:: max(len(solids[i].vertices) // 200, 1)] if i < part_count else lo[i] + corners * (hi[i] - lo[i])
    found = []
    for j in np.argsort(apart)[:4].tolist():
        if j < part_count and np.isfinite(apart[j]):
            tri = solids[j].vertices[solids[j].faces]
            found.append((surface_distance(probe, tri[:: max(len(tri) // 6000, 1)]), j))
    if found and i < part_count or found and best[0] < part_count:
        distance, j = min(found)
        return j, distance
    return best
