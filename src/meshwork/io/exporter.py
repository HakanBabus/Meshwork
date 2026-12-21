"""Standards-compliant glTF 2.0 / GLB (embedded PBR textures + instancing), OBJ, STL, PLY exporter."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals

from ..core.mesh import MeshData
from ..materials.pbr import Material
from ..scene.scene import Scene


def _get_or_build_pbr(mat: Material, cache: dict[int, PBRMaterial]) -> PBRMaterial:
    key = id(mat)
    if key in cache:
        return cache[key]
    pil_maps = mat.get_pil_textures()
    base_rgba = [float(c) for c in mat.base_color]
    pbr_kwargs: dict = {
        "name": mat.name,
        "baseColorFactor": base_rgba,
        "metallicFactor": float(mat.metallic),
        "roughnessFactor": float(mat.roughness),
        "emissiveFactor": list(mat.emissive),
        "doubleSided": bool(mat.double_sided),
        "alphaMode": mat.alpha_mode,
    }
    if pil_maps is not None:
        albedo_img, mr_img, normal_img = pil_maps
        pbr_kwargs["baseColorTexture"] = albedo_img
        pbr_kwargs["metallicRoughnessTexture"] = mr_img
        pbr_kwargs["normalTexture"] = normal_img
        pbr_kwargs["metallicFactor"] = 1.0
        pbr_kwargs["roughnessFactor"] = 1.0
    pbr = PBRMaterial(**pbr_kwargs)
    cache[key] = pbr
    return pbr


def _build_trimesh_with_pbr(mesh: MeshData, mat: Material, mat_cache: dict[int, PBRMaterial]) -> trimesh.Trimesh:
    """Convert MeshData + Meshwork Material into a render/glTF-ready Trimesh with normals, UVs, and PBR."""
    verts, faces, normals, uvs, vcols = mesh.prepare_for_render()
    if len(faces) == 0:
        return trimesh.Trimesh()

    tu, tv = mat.uv_tiling
    if abs(tu - 1.0) > 1e-6 or abs(tv - 1.0) > 1e-6:
        uvs = np.column_stack([uvs[:, 0] * tu, uvs[:, 1] * tv]).astype(np.float32)

    tm = trimesh.Trimesh(vertices=verts, faces=faces, vertex_normals=normals, process=False)

    if mat.use_vertex_colors and vcols is not None:
        tm.visual = trimesh.visual.ColorVisuals(mesh=tm, vertex_colors=(np.clip(vcols, 0.0, 1.0) * 255).astype(np.uint8))
    else:
        pbr = _get_or_build_pbr(mat, mat_cache)
        tm.visual = TextureVisuals(uv=uvs, material=pbr)
    return tm


def scene_to_trimesh_scene(scene: Scene) -> trimesh.Scene:
    """Convert Meshwork Scene to a trimesh.Scene preserving hierarchy, shared PBR materials, and true glTF instancing."""
    ts = trimesh.Scene()
    mat_cache: dict[int, PBRMaterial] = {}
    for name, part in scene.parts.items():
        if part.mesh.triangle_count == 0:
            continue
        tm = _build_trimesh_with_pbr(part.mesh, part.material, mat_cache)
        ts.add_geometry(tm, node_name=name, geom_name=f"geom_{name}", transform=part.transform)

    # True glTF instancing: add template geometry ONCE, reference across N transform nodes!
    for grp in scene.instances.values():
        if not grp.transforms or not grp.pieces:
            continue
        for pc in grp.pieces:
            if pc.mesh.triangle_count == 0:
                continue
            geom_key = f"instgeom_{grp.name}_{pc.suffix}"
            tm = _build_trimesh_with_pbr(pc.mesh, pc.material, mat_cache)
            ts.geometry[geom_key] = tm
            for idx, mat4 in enumerate(grp.transforms):
                node_name = f"{grp.name}_{idx}_{pc.suffix}"
                ts.graph.update(
                    frame_to=node_name,
                    frame_from=ts.graph.base_frame,
                    matrix=mat4,
                    geometry=geom_key,
                )
    return ts


def export_scene(scene: Scene, path: str | Path) -> Path:
    """Export Scene to `.glb`, `.gltf`, `.obj`, `.stl`, or `.ply`."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    ext = out.suffix.lower()

    if ext in (".glb", ".gltf"):
        ts = scene_to_trimesh_scene(scene)
        data = ts.export(file_type=ext.lstrip("."))
        if isinstance(data, bytes):
            out.write_bytes(data)
        elif isinstance(data, dict):
            # Multi-file gltf dictionary
            for fname, blob in data.items():
                target = out if fname.endswith(".gltf") else (out.parent / fname)
                if isinstance(blob, bytes):
                    target.write_bytes(blob)
                else:
                    target.write_text(str(blob), encoding="utf-8")
        else:
            out.write_text(str(data), encoding="utf-8")
        return out

    # Merged mesh formats (.stl, .obj, .ply)
    meshes: list[MeshData] = [p.world_mesh() for p in scene.parts.values() if p.mesh.triangle_count > 0]
    for grp in scene.instances.values():
        for mat4 in grp.transforms:
            for pc in grp.pieces:
                if pc.mesh.triangle_count > 0:
                    meshes.append(pc.mesh.transform(mat4))
    merged = MeshData.combine(meshes)
    merged.to_trimesh(process=False).export(str(out))
    return out
