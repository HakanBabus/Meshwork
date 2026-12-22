"""Token-minimal spatial & geometric auditor: contact graph, floating/clipping/manifold/proportion checks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..core.mesh import MeshData
from ..core.topology import inside, is_closed, nearest, surface_distance, weld
from .scene import Part, Scene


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
            for iss in self.issues:
                sug = f" -> {iss.suggestion}" if iss.suggestion else ""
                lines.append(f"  [{iss.severity}] {iss.code} ({iss.part}): {iss.message}{sug}")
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


def _sample_surface_points(part: Part, max_samples: int = 400) -> np.ndarray:
    """Fast deterministic surface point sampling (vertices + triangle centroids) for proximity & contact analysis."""
    wm = part.world_mesh()
    verts = wm.vertices
    faces = wm.faces
    if len(faces) == 0:
        return verts
    centroids = verts[faces].mean(axis=1)
    pts = np.vstack([verts, centroids])
    if len(pts) > max_samples:
        idx = np.linspace(0, len(pts) - 1, max_samples, dtype=np.int32)
        pts = pts[idx]
    return pts


def _exact_gap(a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray], reach: float) -> float:
    """Distance from the vertices of `a` to the faces of `b`, looking only where they come within `reach`."""
    v = a[0]
    lo, hi = b[0].min(axis=0) - reach, b[0].max(axis=0) + reach
    v = v[np.all((v >= lo) & (v <= hi), axis=1)]
    if not len(v):
        return float("inf")
    v = v[:: max(len(v) // 300, 1)]
    tri = b[0][b[1]]
    tri = tri[np.all((tri.min(axis=1) <= v.max(axis=0) + reach) & (tri.max(axis=1) >= v.min(axis=0) - reach), axis=1)]
    return surface_distance(v, tri[:: max(len(tri) // 6000, 1)])


def _group_ids(adj: dict[str, set[str]]) -> dict[str, int]:
    """Number the connected groups of a contact graph."""
    ids: dict[str, int] = {}
    for start in adj:
        if start in ids:
            continue
        stack, number = [start], len(ids)
        while stack:
            n = stack.pop()
            if n not in ids:
                ids[n] = number
                stack.extend(adj[n])
    return ids


def _aabb_distance(a0: np.ndarray, a1: np.ndarray, b0: np.ndarray, b1: np.ndarray) -> float:
    dx = max(0.0, float(a0[0] - b1[0]), float(b0[0] - a1[0]))
    dy = max(0.0, float(a0[1] - b1[1]), float(b0[1] - a1[1]))
    dz = max(0.0, float(a0[2] - b1[2]), float(b0[2] - a1[2]))
    return float(np.sqrt(dx * dx + dy * dy + dz * dz))


def _aabb_overlap_ratio(a0: np.ndarray, a1: np.ndarray, b0: np.ndarray, b1: np.ndarray) -> tuple[float, float]:
    """Return (overlap_depth_min_axis, overlap_vol_ratio_of_smaller_box)."""
    ov = np.maximum(0.0, np.minimum(a1, b1) - np.maximum(a0, b0))
    if np.any(ov <= 0.0):
        return 0.0, 0.0
    ov_vol = float(ov[0] * ov[1] * ov[2])
    va = float(np.prod(np.maximum(a1 - a0, 1e-6)))
    vb = float(np.prod(np.maximum(b1 - b0, 1e-6)))
    return float(np.min(ov)), ov_vol / max(min(va, vb), 1e-9)


def _has_interior_overlap(points: np.ndarray, target: tuple[np.ndarray, np.ndarray], target_bounds: tuple[np.ndarray, np.ndarray]) -> bool:
    probe = points[::4] if len(points) > 32 else points
    bmin, bmax = target_bounds
    candidates = probe[np.all((probe > bmin) & (probe < bmax), axis=1)]
    threshold = 0.18 * len(probe)
    return len(candidates) > threshold and np.count_nonzero(inside(candidates, *target)) > threshold


def audit_scene(
    scene: Scene,
    contact_tol: float | None = None,
    near_gap_tol: float | None = None,
    check_grounding: bool = False,
) -> AuditReport:
    """Run comprehensive spatial + topological audit on a Scene in milliseconds."""
    bmin, bmax = scene.bounds()
    dims = bmax - bmin
    scene_scale = max(float(np.linalg.norm(dims)), 0.05)

    c_tol = (0.015 * scene_scale) if contact_tol is None else float(contact_tol)
    g_tol = (0.045 * scene_scale) if near_gap_tol is None else float(near_gap_tol)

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

    bounds_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    pts_map: dict[str, np.ndarray] = {}
    solid_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for name, part in scene.parts.items():
        wm = part.world_mesh()
        stats = check_mesh(wm, name, part.tags)
        if stats is None:
            continue
        if stats["watertight"]:
            watertight_count += 1
        b0, b1 = wm.bounds
        bounds_map[name] = (b0, b1)
        pts = _sample_surface_points(part)
        pts_map[name] = pts
        solid_map[name] = weld(wm.vertices, wm.faces)

    for name, group in scene.instances.items():
        if not group.transforms:
            continue
        transforms = np.asarray(group.transforms, dtype=np.float32)
        finite = np.isfinite(transforms).all(axis=(1, 2))
        singular = np.linalg.slogdet(transforms[finite, :3, :3])[0] == 0
        invalid_count = np.count_nonzero(~finite) + np.count_nonzero(singular)
        if invalid_count:
            issues.append(AuditIssue("ERROR", "DEGENERATE", name, f"{invalid_count} non-finite or singular instance transforms in float32."))
        for piece in group.pieces:
            check_mesh(piece.mesh, f"{name}/{piece.suffix}", group.tags)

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

    # Adjacency for connectivity / floating check
    adj: dict[str, set[str]] = {n: set() for n in bounds_map}
    nearest_dist: dict[str, tuple[float, str]] = {n: (float("inf"), "") for n in bounds_map}
    near_gap_candidates: list[tuple[str, str, float, bool]] = []
    unsure: list[tuple[str, str, float, bool]] = []

    valid_names = list(bounds_map.keys())
    for i in range(len(valid_names)):
        na = valid_names[i]
        pa = scene.parts[na]
        a0, a1 = bounds_map[na]
        for j in range(i + 1, len(valid_names)):
            nb = valid_names[j]
            pb = scene.parts[nb]
            b0, b1 = bounds_map[nb]

            box_d = _aabb_distance(a0, a1, b0, b1)
            # Track rough nearest neighbor even if far
            if box_d < nearest_dist[na][0]:
                nearest_dist[na] = (box_d, nb)
            if box_d < nearest_dist[nb][0]:
                nearest_dist[nb] = (box_d, na)

            if box_d > g_tol * 1.5:
                continue

            surf_d = float(nearest(pts_map[na], pts_map[nb]).min())

            if surf_d < nearest_dist[na][0]:
                nearest_dist[na] = (surf_d, nb)
            if surf_d < nearest_dist[nb][0]:
                nearest_dist[nb] = (surf_d, na)

            declared = (
                (nb in pa.allow_overlap_with)
                or (na in pb.allow_overlap_with)
                or (pa.parent == nb)
                or (pb.parent == na)
                or ("terrain" in pa.tags)
                or ("terrain" in pb.tags)
                or ("water" in pa.tags)
                or ("water" in pb.tags)
            )

            ov_depth, ov_ratio = _aabb_overlap_ratio(a0, a1, b0, b1)
            # Check deep true interior penetration if undeclared and AABBs strongly overlap
            severe_clip = False
            if not declared and ov_ratio > 0.12 and ov_depth > c_tol:
                sa, sb = solid_map[na], solid_map[nb]
                if is_closed(sa[1]) and is_closed(sb[1]):
                    severe_clip = _has_interior_overlap(pts_map[na], sb, (b0, b1)) or _has_interior_overlap(
                        pts_map[nb], sa, (a0, a1)
                    )

            if severe_clip:
                adj[na].add(nb)
                adj[nb].add(na)
                contacts.append(ContactEdge(na, nb, "OVERLAPPING", 0.0, False))
                issues.append(
                    AuditIssue(
                        "WARN",
                        "UNINTENDED_OVERLAP",
                        f"{na}+{nb}",
                        f"Substantial overlap (min axis={ov_depth:.4f}m, vol_ratio={ov_ratio:.2f}) not declared.",
                        f"Adjust offset/socket or call scene.allow_overlap('{na}', '{nb}') if intentional.",
                    )
                )
            elif surf_d <= c_tol or ov_depth > 0.0:
                adj[na].add(nb)
                adj[nb].add(na)
                rel = "ATTACHED" if declared else "CONTACT"
                contacts.append(ContactEdge(na, nb, rel, surf_d, declared))
            else:
                unsure.append((na, nb, surf_d, declared))

    # Samples miss the middle of large flat faces. Measure to the real triangles, but only where a part still looks loose.
    group = _group_ids(adj)
    for na, nb, surf_d, declared in sorted(unsure, key=lambda c: c[2]):
        if group[na] == group[nb]:
            continue
        gap = min(surf_d, _exact_gap(solid_map[na], solid_map[nb], g_tol), _exact_gap(solid_map[nb], solid_map[na], g_tol))
        for one, other in ((na, nb), (nb, na)):
            if gap < nearest_dist[one][0]:
                nearest_dist[one] = (gap, other)
        if gap <= c_tol:
            adj[na].add(nb)
            adj[nb].add(na)
            contacts.append(ContactEdge(na, nb, "ATTACHED" if declared else "CONTACT", gap, declared))
            old, new = group[nb], group[na]
            group = {n: new if g == old else g for n, g in group.items()}
        elif gap <= g_tol and not ({"decorative"} & (scene.parts[na].tags | scene.parts[nb].tags)):
            near_gap_candidates.append((na, nb, gap, declared))

    # Compute connected components once, then evaluate NEAR_GAP & FLOATING cleanly
    comp_id: dict[str, int] = {}
    components: list[set[str]] = []
    for n in valid_names:
        if n in comp_id:
            continue
        cid = len(components)
        comp: set[str] = set()
        stack = [n]
        while stack:
            cur = stack.pop()
            if cur in comp:
                continue
            comp.add(cur)
            comp_id[cur] = cid
            stack.extend(adj[cur] - comp)
        components.append(comp)

    # Only warn about parts that are not already connected, and once per loose piece: at its smallest gap.
    near_gap_candidates.sort(key=lambda c: c[2])
    told: set[frozenset[int]] = set()
    for na, nb, surf_d, declared in near_gap_candidates:
        pair = frozenset((comp_id[na], comp_id[nb]))
        if len(pair) == 2 and pair not in told:
            told.add(pair)
            contacts.append(ContactEdge(na, nb, "NEAR_GAP", surf_d, declared))
            issues.append(
                AuditIssue(
                    "WARN",
                    "NEAR_GAP",
                    f"{na}<->{nb}",
                    f"Small gap of {surf_d:.4f}m between disconnected nearby parts.",
                    f"Attach '{na}' to '{nb}' via sockets.",
                )
            )

    # Connectivity / floating detection (only meaningful for assemblies with >= 2 parts)
    if len(valid_names) >= 2 and len(components) > 1:
        def _comp_key(c: set[str]) -> tuple[int, int]:
            has_g = int(any("ground" in scene.parts[x].tags or "terrain" in scene.parts[x].tags for x in c))
            return (has_g, len(c))

        main_comp = max(components, key=_comp_key)
        for comp in components:
            if comp is main_comp:
                continue
            for n in sorted(comp):
                p = scene.parts[n]
                if "floating_ok" in p.tags or "water" in p.tags:
                    continue
                b0, _ = bounds_map[n]
                if scene.terrain is None and abs(float(b0[1] - bmin[1])) <= c_tol:
                    continue
                nd, n_other = nearest_dist[n]
                issues.append(
                    AuditIssue(
                        "WARN",
                        "FLOATING",
                        n,
                        f"Disconnected from main assembly (nearest='{n_other}', gap={nd:.4f}m).",
                        f"Use scene.attach('{n}', ..., '{n_other}', ...) or scene.seat_on('{n}').",
                    )
                )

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
