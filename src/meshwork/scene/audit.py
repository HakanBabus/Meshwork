"""Token-minimal spatial & geometric auditor: contact graph, floating/clipping/manifold/proportion checks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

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
            lines.append("  All parts grounded/connected, valid geometry, zero unintended overlaps or floating gaps.")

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
    total_open = 0
    total_nm = 0
    total_inv = 0
    total_zero = 0

    part_names = list(scene.parts.keys())
    bounds_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    pts_map: dict[str, np.ndarray] = {}
    tree_map: dict[str, cKDTree] = {}
    tm_map: dict[str, Any] = {}

    for name, part in scene.parts.items():
        wm = part.world_mesh()
        if wm.triangle_count == 0 or wm.vertex_count == 0:
            issues.append(AuditIssue("ERROR", "DEGENERATE", name, "Part has 0 triangles or vertices."))
            continue
        if not np.all(np.isfinite(wm.vertices)):
            issues.append(AuditIssue("ERROR", "DEGENERATE", name, "Part contains NaN or Inf vertex coordinates."))
            continue
        b0, b1 = wm.bounds
        bounds_map[name] = (b0, b1)
        pts = _sample_surface_points(part)
        pts_map[name] = pts
        tree_map[name] = cKDTree(pts)
        tm = wm.to_trimesh(process=True)
        tm_map[name] = tm

        # Exact float32 Meshy/STL-grade topology check
        stats = wm.topology_stats()
        allow_open = ("water" in part.tags) or ("open" in part.tags)
        if not allow_open:
            total_open += int(stats["open_edges"])
            total_nm += int(stats["non_manifold_edges"])
            total_inv += int(stats["inverted_edges"])
            total_zero += int(stats["zero_area_tris"])

        if stats["watertight"]:
            watertight_count += 1
        elif not allow_open:
            if int(stats["non_manifold_edges"]) > 0:
                issues.append(
                    AuditIssue(
                        "WARN",
                        "NON_MANIFOLD_EDGES",
                        name,
                        f"{stats['non_manifold_edges']} non-manifold edges detected in float32 precision.",
                        "Call mesh.repair(force_manifold=True) or avoid coplanar stacked faces.",
                    )
                )
            if int(stats["inverted_edges"]) > 0:
                issues.append(
                    AuditIssue(
                        "WARN",
                        "INVERTED_NORMALS",
                        name,
                        f"{stats['inverted_edges']} edges have opposing face winding.",
                        "Call mesh.repair() to unify outward winding.",
                    )
                )
            if int(stats["zero_area_tris"]) > 0:
                issues.append(
                    AuditIssue(
                        "WARN",
                        "ZERO_AREA_TRIS",
                        name,
                        f"{stats['zero_area_tris']} zero-area/degenerate triangles in float32 precision.",
                        "Call mesh.repair() or increase tiny bevel/pole clearance.",
                    )
                )
            if int(stats["open_edges"]) > 0:
                issues.append(
                    AuditIssue(
                        "WARN",
                        "OPEN_EDGES",
                        name,
                        f"{stats['open_edges']} open boundary edges (holes — not watertight!).",
                        "Use decal_plate()/plane(..., thickness=0.001) instead of 0-thickness plane(), or call mesh.repair().",
                    )
                )

    if check_grounding and len(bounds_map) > 0 and abs(float(bmin[1])) > 0.02 * scene_scale:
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

            # Surface-to-surface proximity via KDTree
            d_ab = float(tree_map[nb].query(pts_map[na], k=1)[0].min())
            d_ba = float(tree_map[na].query(pts_map[nb], k=1)[0].min())
            surf_d = min(d_ab, d_ba)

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
                tma, tmb = tm_map[na], tm_map[nb]
                if tma.is_watertight and tmb.is_watertight:
                    probe = pts_map[na][::4] if len(pts_map[na]) > 32 else pts_map[na]
                    try:
                        inside_ratio = float(np.mean(tmb.contains(probe)))
                        if inside_ratio > 0.18:
                            severe_clip = True
                    except Exception:
                        pass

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
            elif surf_d <= g_tol and not ("decorative" in pa.tags or "decorative" in pb.tags):
                near_gap_candidates.append((na, nb, surf_d, declared))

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

    # Filter NEAR_GAP: only warn when two nearby parts are NOT connected in the same assembly component!
    for na, nb, surf_d, declared in near_gap_candidates:
        if comp_id.get(na) != comp_id.get(nb):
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
        total_triangles=scene.total_triangles(),
        dims_whd=(float(dims[0]), float(dims[1]), float(dims[2])),
        min_y=float(bmin[1]),
        watertight_parts=watertight_count,
        open_edges=total_open,
        non_manifold_edges=total_nm,
        inverted_edges=total_inv,
        zero_area_tris=total_zero,
        issues=issues,
        contacts=contacts,
    )
