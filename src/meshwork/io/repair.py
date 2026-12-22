"""Built-in free Mesh Repair & Topology Validator for any .glb/.gltf/.stl/.obj/.ply file."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..core.mesh import MeshData
from ..core.topology import LazyModule

trimesh = LazyModule("trimesh")


def inspect_mesh_file(path: str | Path) -> dict[str, Any]:
    """Run exact Meshy/STL-Repair-grade topology inspection on any exported 3D mesh file (.glb/.stl/.obj/.ply)."""
    p = Path(path)
    loaded = trimesh.load(str(p))
    if isinstance(loaded, trimesh.Scene):
        verts_all, faces_all = [], []
        off = 0
        for node_name in loaded.graph.nodes_geometry:
            mat, geom_name = loaded.graph[node_name]
            g = loaded.geometry[geom_name].copy()
            g.apply_transform(mat)
            verts_all.append(np.asarray(g.vertices, dtype=np.float64))
            faces_all.append(np.asarray(g.faces, dtype=np.int32) + off)
            off += len(g.vertices)
        if not verts_all:
            return {"file": str(p), "faces": 0, "watertight": False}
        md = MeshData(np.vstack(verts_all), np.vstack(faces_all))
    else:
        md = MeshData(np.asarray(loaded.vertices, dtype=np.float64), np.asarray(loaded.faces, dtype=np.int32))
    stats = md.topology_stats()
    b0, b1 = md.bounds
    sz = b1 - b0
    return {
        "file": str(p),
        "dims_whd_m": [round(float(x), 4) for x in sz],
        **stats,
    }


def repair_mesh_file(
    input_path: str | Path,
    output_path: str | Path,
    solid_union: bool = False,
    thicken_open: float = 0.001,
) -> dict[str, Any]:
    """Repair degenerate triangles, open sheets/holes, inverted winding, and non-manifold edges in any GLB/STL/OBJ!

    - Preserves per-part PBR materials & scene hierarchy when saving `.glb` (unless `solid_union=True`).
    - Thickens 0-thickness open sheets (`plane` decals/screens) by `thicken_open` meters so they become 100% watertight solids!
    - When `solid_union=True`, merges all shells into 1 single print-ready Manifold3D watertight solid!
    """
    inp = Path(input_path)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    before = inspect_mesh_file(inp)

    loaded = trimesh.load(str(inp))

    def _fix_single_tm(tm: trimesh.Trimesh) -> trimesh.Trimesh:
        orig_visual = tm.visual
        v32 = np.asarray(tm.vertices, dtype=np.float32).astype(np.float64)
        f = np.asarray(tm.faces, dtype=np.int32)
        if len(f) == 0:
            return tm
        # 1. Inspect raw topology BEFORE any modifications so we know if it is genuinely an open sheet
        raw_md = MeshData(v32, f)
        st_raw = raw_md.topology_stats()
        if st_raw["watertight"]:
            return tm

        # A closed body with pinholes gets its holes filled. Only real sheets are thickened below.
        filled = raw_md.repair(force_manifold=False)
        if 0 < st_raw["open_edges"] < 0.1 * st_raw["faces"] and filled.topology_stats()["watertight"]:
            return trimesh.Trimesh(vertices=filled.vertices, faces=filled.faces, visual=orig_visual if len(filled.vertices) == len(tm.vertices) else None, process=False)

        # 2. First try smart micro-weld + winding repair (collapses micro-sliver bevel caps WITHOUT punching holes!)
        preserved_uvs: np.ndarray | None = None
        if st_raw["open_edges"] > 0 and thicken_open > 1e-6:
            # Genuinely an open sheet (e.g. 0-thickness screen/sticker/legend quad!) -> thicken while preserving UVs!
            orig_uv = getattr(orig_visual, "uv", None)
            if orig_uv is not None and len(orig_uv) == len(tm.vertices):
                v = np.asarray(tm.vertices, dtype=np.float64)
                fc = f.copy()
                tmp = trimesh.Trimesh(vertices=v, faces=fc, process=False)
                vn = np.asarray(tmp.vertex_normals, dtype=np.float64)
                n_v = len(v)
                v_back = v - vn * float(thicken_open)
                f_back = fc[:, [0, 2, 1]] + n_v
                edges = np.vstack([fc[:, [0, 1]], fc[:, [1, 2]], fc[:, [2, 0]]])
                v_q = np.round(v.astype(np.float32), 5)
                _, inv_v = np.unique(v_q, axis=0, return_inverse=True)
                q_edges = inv_v[edges]
                undir_q = np.sort(q_edges, axis=1)
                _, inv_e, counts_e = np.unique(undir_q, axis=0, return_inverse=True, return_counts=True)
                bnd_edges = edges[counts_e[inv_e] == 1]
                wall_faces = []
                for a, b in bnd_edges:
                    a2, b2 = int(a) + n_v, int(b) + n_v
                    wall_faces.append([int(b), int(a), a2])
                    wall_faces.append([int(b), a2, b2])
                all_v = np.vstack([v, v_back])
                all_f = np.vstack([fc, f_back, np.asarray(wall_faces, dtype=np.int32)]) if wall_faces else np.vstack([fc, f_back])
                all_uv = np.vstack([np.asarray(orig_uv, dtype=np.float32), np.asarray(orig_uv, dtype=np.float32)])
                repaired = MeshData(all_v, all_f, uvs=all_uv, uv_mode="preserve")
                preserved_uvs = all_uv
            else:
                tm_open = raw_md.repair(force_manifold=False).to_trimesh(process=True)
                v = np.asarray(tm_open.vertices, dtype=np.float64)
                fc = np.asarray(tm_open.faces, dtype=np.int32)
                vn = np.asarray(tm_open.vertex_normals, dtype=np.float64)
                n_v = len(v)
                v_back = v - vn * float(thicken_open)
                f_back = fc[:, [0, 2, 1]] + n_v
                edges = tm_open.edges
                undir = np.sort(edges, axis=1)
                _, inv, counts = np.unique(undir, axis=0, return_inverse=True, return_counts=True)
                bnd_edges = edges[counts[inv] == 1]
                wall_faces = []
                for a, b in bnd_edges:
                    a2, b2 = int(a) + n_v, int(b) + n_v
                    wall_faces.append([int(b), int(a), a2])
                    wall_faces.append([int(b), a2, b2])
                all_v = np.vstack([v, v_back])
                all_f = np.vstack([fc, f_back, np.asarray(wall_faces, dtype=np.int32)]) if wall_faces else np.vstack([fc, f_back])
                repaired = MeshData(all_v, all_f).repair(force_manifold=True)
        else:
            repaired = raw_md.repair(force_manifold=False)
            st2 = repaired.topology_stats()
            if not st2["watertight"]:
                repaired = repaired.repair(force_manifold=True)

        out_tm = repaired.to_trimesh(process=False)
        if hasattr(orig_visual, "material") and orig_visual.material is not None:
            if preserved_uvs is not None and len(preserved_uvs) == len(out_tm.vertices):
                out_tm.visual = trimesh.visual.TextureVisuals(uv=preserved_uvs, material=orig_visual.material)
            else:
                # Re-project clean box UVs onto repaired geometry to keep material color/PBR intact
                rv, rf, rn, ruv, _ = repaired.prepare_for_render(uv_mode="box")
                out_tm = trimesh.Trimesh(vertices=rv, faces=rf, vertex_normals=rn, process=False)
                out_tm.visual = trimesh.visual.TextureVisuals(uv=ruv, material=orig_visual.material)
        return out_tm

    if solid_union:
        from ..geometry.csg import csg_union

        meshes: list[MeshData] = []
        if isinstance(loaded, trimesh.Scene):
            for node_name in loaded.graph.nodes_geometry:
                mat, geom_name = loaded.graph[node_name]
                g = _fix_single_tm(loaded.geometry[geom_name].copy())
                if len(g.faces) == 0:
                    continue
                g.apply_transform(mat)
                meshes.append(MeshData(np.asarray(g.vertices), np.asarray(g.faces)))
        else:
            g = _fix_single_tm(loaded)
            meshes.append(MeshData(np.asarray(g.vertices), np.asarray(g.faces)))
        solid = csg_union(meshes[0], *meshes[1:]) if len(meshes) > 1 else meshes[0]
        solid.to_trimesh(process=True).export(str(out))
    elif isinstance(loaded, trimesh.Scene):
        repaired_scene = trimesh.Scene()
        fixed_geoms: dict[str, trimesh.Trimesh] = {}
        for gname, g in loaded.geometry.items():
            fg = _fix_single_tm(g.copy())
            if len(fg.faces) > 0:
                fixed_geoms[gname] = fg
                repaired_scene.geometry[gname] = fg
        for node_name in loaded.graph.nodes_geometry:
            mat, geom_name = loaded.graph[node_name]
            if geom_name in fixed_geoms:
                repaired_scene.graph.update(
                    frame_to=node_name,
                    frame_from=repaired_scene.graph.base_frame,
                    matrix=mat,
                    geometry=geom_name,
                )
        repaired_scene.export(str(out))
    else:
        _fix_single_tm(loaded).export(str(out))

    after = inspect_mesh_file(out)
    return {"before": before, "after": after}
