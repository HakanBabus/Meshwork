"""Dependency-free writers for GLB, glTF, OBJ, STL, PLY, 3MF, USDZ, and STEP."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import re
import struct
import zipfile
from collections.abc import Iterator
from copy import copy
from dataclasses import replace
from html import escape
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ..core.mesh import MeshData
from ..core.topology import edge_groups, face_shells, weld
from ..materials.pbr import Material
from ..materials.procedural import warm_textures
from ..scene.scene import Scene

GENERATOR = "Meshwork (https://github.com/HakanBabus/Meshwork)"  # shown by engines and viewers as the source of the file
_WHITE = (1.0, 1.0, 1.0, 1.0)
_Z_UP = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.float64)


def _linear(rgb: Any) -> list[float]:
    """Material colours are sRGB, as on screen. glTF and USD store linear light."""
    return [float(max(c, 0.0)) ** 2.2 for c in rgb]


def _sourced(scene: Scene) -> Iterator[tuple[str, str, MeshData, Material, np.ndarray, tuple[float, ...]]]:
    """Every visible object as `(part or group name, name, mesh, material, transform, tint)`; repeats share their mesh object."""
    for name, part in scene.parts.items():
        if part.mesh.triangle_count:
            yield name, name, part.mesh, part.material, np.asarray(part.transform), _WHITE
    for name, grp in scene.instances.items():
        colors = grp.colors if grp.colors is not None and len(grp.colors) == len(grp.transforms) else None
        for pc in grp.pieces:
            if pc.mesh.triangle_count:
                for i, m in enumerate(grp.transforms):
                    yield name, f"{grp.name}_{i}_{pc.suffix}", pc.mesh, pc.material, np.asarray(m), tuple(map(float, colors[i])) if colors is not None else _WHITE


def _placed(scene: Scene) -> Iterator[tuple[str, MeshData, Material, np.ndarray, tuple[float, ...]]]:
    return (item[1:] for item in _sourced(scene))


def _vertex_colors(colors: np.ndarray) -> np.ndarray:
    rgba = np.clip(colors, 0.0, 1.0).astype(np.float64)
    rgba[:, :3] **= 2.2
    return np.round(rgba * 65535.0).astype(np.uint16)


def _image_bytes(pixels: np.ndarray, limit: int | None, quality: int) -> bytes:
    img = Image.fromarray(pixels)
    if limit and max(img.size) > limit:
        img.thumbnail((limit, limit), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality, subsampling=0)
    return buf.getvalue()


def _render_mesh(mesh: MeshData, mat: Material) -> tuple[np.ndarray, ...]:
    pos, faces, normals, uvs, colors = mesh.prepare_for_render()
    return pos, faces, normals, uvs * np.asarray(mat.uv_tiling, dtype=np.float32), colors if mat.use_vertex_colors else None


# ---------------------------------------------------------------------------
# glTF 2.0
# ---------------------------------------------------------------------------


class _Gltf:
    def __init__(self, texture_limit: int | None) -> None:
        self.limit = texture_limit
        self.blob = bytearray()
        self.images: dict[int, int] = {}
        self.pictures: dict[bytes, int] = {}  # by content, so equal textures are stored once
        self.materials: dict[tuple, int] = {}
        self.looks: dict[str, int] = {}
        self.meshes: dict[tuple, int] = {}
        self.primitives: dict[tuple[int, int], dict[str, Any]] = {}
        self.keep: list[Any] = []  # ids are only unique while the objects are alive
        self.used: set[str] = set()
        self.tree: dict[str, Any] = {"asset": {"version": "2.0", "generator": GENERATOR}, "scene": 0, "scenes": [{"nodes": []}]}

    def add(self, key: str, value: dict[str, Any]) -> int:
        items = self.tree.setdefault(key, [])
        items.append(value)
        return len(items) - 1

    def view(self, data: bytes, target: int | None = None) -> int:
        self.blob += b"\0" * (-len(self.blob) % 4)
        view = {"buffer": 0, "byteOffset": len(self.blob), "byteLength": len(data)}
        if target:
            view["target"] = target
        self.blob += data
        return self.add("bufferViews", view)

    def accessor(self, arr: np.ndarray, kind: str, component: int, target: int | None = None, bounds: bool = False, normalized: bool = False) -> int:
        acc: dict[str, Any] = {"bufferView": self.view(arr.tobytes(), target), "componentType": component, "count": len(arr), "type": kind}
        if bounds:
            acc["min"], acc["max"] = arr.min(axis=0).tolist(), arr.max(axis=0).tolist()
        if normalized:
            acc["normalized"] = True
        return self.add("accessors", acc)

    def texture(self, pixels: np.ndarray, quality: int) -> dict[str, int]:
        if id(pixels) not in self.images:
            self.keep.append(pixels)
            digest = hashlib.blake2b(np.ascontiguousarray(pixels).tobytes() + repr((pixels.shape, quality)).encode()).digest()
            if digest not in self.pictures:
                if not self.pictures:
                    self.add("samplers", {"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497})
                image = self.add("images", {"mimeType": "image/jpeg", "bufferView": self.view(_image_bytes(pixels, self.limit, quality))})
                self.pictures[digest] = self.add("textures", {"sampler": 0, "source": image})
            self.images[id(pixels)] = self.pictures[digest]
        return {"index": self.images[id(pixels)]}

    def material(self, mat: Material, tint: tuple[float, ...], white: bool = False) -> int:
        key = (id(mat), tint, white)
        if key in self.materials:
            return self.materials[key]
        self.keep.append(mat)
        base = [1.0, 1.0, 1.0, 1.0] if white else [float(c) for c in mat.base_color]
        base = [a * b for a, b in zip(base, tint)]
        base[:3] = _linear(base[:3])
        pbr: dict[str, Any] = {"baseColorFactor": base, "metallicFactor": float(mat.metallic), "roughnessFactor": float(mat.roughness)}
        out: dict[str, Any] = {"name": mat.name, "pbrMetallicRoughness": pbr}
        maps = None if white else mat.get_texture_arrays()
        glow = max(1.0, max(mat.emissive))
        if maps is not None:
            pbr.update(baseColorTexture=self.texture(maps[0], 92), metallicRoughnessTexture=self.texture(maps[1], 92), metallicFactor=1.0, roughnessFactor=1.0)
            out["normalTexture"] = self.texture(maps[2], 95)
        if max(mat.emissive) > 0.0:
            out["emissiveFactor"] = [float(c) / glow for c in mat.emissive]
            if maps is not None:
                out["emissiveTexture"] = self.texture(maps[0], 92)  # lit screens glow with their own picture
        if mat.alpha_mode != "OPAQUE" or base[3] < 1.0:
            out["alphaMode"] = "BLEND"
        if mat.double_sided:
            out["doubleSided"] = True
        ext: dict[str, Any] = {}
        if mat.transmission > 0.0:  # refraction replaces alpha blending
            ext["KHR_materials_transmission"] = {"transmissionFactor": float(mat.transmission)}
            ext["KHR_materials_ior"] = {"ior": float(mat.ior)}
            out.pop("alphaMode", None)
            base[3] = 1.0
        if mat.clearcoat > 0.0:
            ext["KHR_materials_clearcoat"] = {"clearcoatFactor": float(mat.clearcoat), "clearcoatRoughnessFactor": float(mat.clearcoat_roughness)}
        if max(mat.emissive) * mat.emissive_strength > 1.0:
            ext["KHR_materials_emissive_strength"] = {"emissiveStrength": float(mat.emissive_strength * glow)}
        if ext:
            out["extensions"] = ext
            self.used.update(ext)
        look = json.dumps(out, sort_keys=True)
        if look not in self.looks:
            self.looks[look] = self.add("materials", out)
        self.materials[key] = self.looks[look]
        return self.materials[key]

    def primitive(self, pos: np.ndarray, faces: np.ndarray, normals: np.ndarray, uvs: np.ndarray, colors: np.ndarray | None) -> dict[str, Any]:
        small = len(pos) < 65535
        uv = np.column_stack([uvs[:, 0], 1.0 - uvs[:, 1]]).astype(np.float32)  # glTF puts v = 0 at the top
        attributes = {
            "POSITION": self.accessor(pos.astype(np.float32), "VEC3", 5126, 34962, bounds=True),
            "NORMAL": self.accessor(normals.astype(np.float32), "VEC3", 5126, 34962),
            "TEXCOORD_0": self.accessor(uv, "VEC2", 5126, 34962),
        }
        if colors is not None:
            attributes["COLOR_0"] = self.accessor(_vertex_colors(colors), "VEC4", 5123, 34962, normalized=True)
        index = faces.reshape(-1).astype(np.uint16 if small else np.uint32)
        return {"attributes": attributes, "indices": self.accessor(index, "SCALAR", 5123 if small else 5125, 34963)}

    def mesh(self, name: str, mesh: MeshData, mat: Material, tint: tuple[float, ...]) -> int:
        key = (id(mesh), id(mat), tint)
        if key in self.meshes:
            return self.meshes[key]
        shape = (id(mesh), id(mat))
        if shape not in self.primitives:
            self.keep.append(mesh)
            self.primitives[shape] = self.primitive(*_render_mesh(mesh, mat))
        primitive = {**self.primitives[shape], "material": self.material(mat, tint, "COLOR_0" in self.primitives[shape]["attributes"])}
        self.meshes[key] = self.add("meshes", {"name": name, "primitives": [primitive]})
        return self.meshes[key]


def _node(g: _Gltf, name: str, mesh: MeshData, mat: Material, transform: np.ndarray, tint: tuple[float, ...]) -> int:
    node: dict[str, Any] = {"name": name, "mesh": g.mesh(name, mesh, mat, tint)}
    if not np.array_equal(transform, np.eye(4)):
        node["matrix"] = [float(x) for x in transform.T.reshape(-1)]
    return g.add("nodes", node)


def _merged_nodes(g: _Gltf, scene: Scene) -> list[int]:
    """One node for the still body and one per moving group, each with one primitive per material.

    See-through parts stay separate so engines can sort them, and big repeats stay instanced.
    """
    owner = scene.mover_of()
    pivots = {label: scene.pivot_point(m.pivot) for label, m in scene.moving.items()}
    big = {n for n, grp in scene.instances.items() if grp.total_triangles > 20_000 and grp.instance_count > 1}
    batches: dict[str, dict[tuple[int, bool], list[tuple]]] = {}
    loose: dict[str, list[int]] = {}
    base = scene.name if scene.name not in scene.moving else f"{scene.name}_body"
    scene, bendy = _split_skins(scene)
    for source, name, mesh, mat, m, tint in _sourced(scene):
        label = owner.get(source, base)
        shift = np.eye(4)
        shift[:3, 3] = -pivots.get(label, np.zeros(3))
        local = shift @ m
        if source in big or mat.transmission > 0.0 or mat.alpha_mode != "OPAQUE" or mat.base_color[3] * tint[3] < 1.0:
            loose.setdefault(label, []).append(_node(g, name, mesh, mat, local, tint))
            continue
        pos, faces, normals, uvs, colors = _render_mesh(mesh, mat)
        normals = normals @ np.linalg.inv(local[:3, :3])
        normals = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-20)
        faces = faces if np.linalg.det(local[:3, :3]) >= 0 else faces[:, ::-1]
        key = (g.material(mat, tint, colors is not None), colors is not None)
        batches.setdefault(label, {}).setdefault(key, []).append((pos @ local[:3, :3].T + local[:3, 3], faces, normals, uvs, colors))
    meshes: dict[str, int] = {}
    for label in batches:
        primitives = []
        for (material, tinted), items in batches.get(label, {}).items():
            pos, faces, normals, uvs, colors = zip(*items)
            start = np.cumsum([0, *(len(p) for p in pos[:-1])])
            joined = np.concatenate([f.astype(np.int64) + o for f, o in zip(faces, start)])
            primitives.append({**g.primitive(np.concatenate(pos), joined, np.concatenate(normals), np.concatenate(uvs), np.concatenate(colors) if tinted else None), "material": material})
        meshes[label] = g.add("meshes", {"name": label, "primitives": primitives})
    still = []
    if base in meshes or base in loose:
        node: dict[str, Any] = {"name": base}
        if base in meshes:
            node["mesh"] = meshes[base]
        if base in loose:
            node["children"] = loose[base]
        still.append(g.add("nodes", node))
    return still + _group_nodes(g, scene, meshes, loose, bendy)


def _separate_nodes(g: _Gltf, scene: Scene) -> list[int]:
    """One node per part. With animation clips, moving parts hang under the node of their group."""
    if not scene.clips() and not scene.skins:
        return [_node(g, *item) for item in _placed(scene)]
    scene, bendy = _split_skins(scene)
    owner = scene.mover_of()
    roots: list[int] = []
    held: dict[str, list[int]] = {}
    for source, name, mesh, mat, m, tint in _sourced(scene):
        label = owner.get(source)
        if label is None:
            roots.append(_node(g, name, mesh, mat, m, tint))
            continue
        shift = np.eye(4)
        shift[:3, 3] = -scene.pivot_point(scene.moving[label].pivot)
        held.setdefault(label, []).append(_node(g, name, mesh, mat, shift @ m, tint))
    return roots + _group_nodes(g, scene, {}, held, bendy)


def _split_skins(scene: Scene) -> tuple[Scene, Scene | None]:
    """The scene without the parts that bend, and the scene to read those from."""
    if not scene.skins:
        return scene, None
    rest = copy(scene)
    rest.parts = {n: p for n, p in scene.parts.items() if n not in scene.skins}
    # Pivots may name a part that bends, so they are fixed here.
    rest.moving = {k: replace(m, pivot=tuple(scene.pivot_point(m.pivot))) for k, m in scene.moving.items()}
    return rest, scene


def _skinned_node(g: _Gltf, scene: Scene, name: str, joints: dict[str, int]) -> int:
    """A part that bends. Its corners are stored in world space, because glTF ignores the place of a skinned node."""
    part, skin = scene.parts[name], scene.skins[name]
    m = np.asarray(part.transform)
    pos, faces, normals, uvs, colors = _render_mesh(part.mesh, part.material)
    world = pos @ m[:3, :3].T + m[:3, 3]
    normals = normals @ np.linalg.inv(m[:3, :3])
    normals = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-20)
    faces = faces if np.linalg.det(m[:3, :3]) >= 0 else faces[:, ::-1]
    weights = scene.joint_weights(name, world)
    four = np.argsort(-weights, axis=1, kind="stable")[:, :4]
    pull = np.take_along_axis(weights, four, axis=1)
    four = np.pad(np.where(pull > 0.0, four, 0), ((0, 0), (0, 4 - four.shape[1])))
    pull = np.pad(pull, ((0, 0), (0, 4 - pull.shape[1]))).astype(np.float32)
    pull /= pull.sum(axis=1, keepdims=True)
    primitive = g.primitive(world, faces, normals, uvs, colors)
    primitive["attributes"]["JOINTS_0"] = g.accessor(four.astype(np.uint16), "VEC4", 5123, 34962)
    primitive["attributes"]["WEIGHTS_0"] = g.accessor(pull, "VEC4", 5126, 34962)
    primitive["material"] = g.material(part.material, _WHITE, colors is not None)
    back = np.tile(np.eye(4), (len(skin.joints), 1, 1))
    for i, joint in enumerate(skin.joints):
        back[i, :3, 3] = -scene.pivot_point(scene.moving[joint].pivot)
    index = g.add("skins", {"name": name, "joints": [joints[j] for j in skin.joints], "inverseBindMatrices": g.accessor(back.transpose(0, 2, 1).astype(np.float32).reshape(-1, 16), "MAT4", 5126)})
    return g.add("nodes", {"name": name, "mesh": g.add("meshes", {"name": name, "primitives": [primitive]}), "skin": index})


def _group_nodes(g: _Gltf, scene: Scene, meshes: dict[str, int], children: dict[str, list[int]], bendy: Scene | None = None) -> list[int]:
    """A node at the pivot of every moving group, carried groups inside their carrier, and the clips that move them."""
    pulled = {j for skin in bendy.skins.values() for j in skin.joints} if bendy else set()
    used = {c for label in ({*meshes, *children} & set(scene.moving)) | pulled for c in scene.carriers(label)}
    order = sorted((label for label in scene.moving if label in used), key=lambda n: len(scene.carriers(n)))
    rest = {}
    for label in order:
        mover = scene.moving[label]
        rest[label] = scene.pivot_point(mover.pivot) - (scene.pivot_point(scene.moving[mover.parent].pivot) if mover.parent else 0.0)
    made: dict[str, int] = {}
    for label in reversed(order):  # what is carried comes first, so its carrier can list it
        node: dict[str, Any] = {"name": label, "translation": [float(x) for x in rest[label]]}
        if label in meshes:
            node["mesh"] = meshes[label]
        held = [*children.get(label, []), *(made[n] for n in order if scene.moving[n].parent == label)]
        if held:
            node["children"] = held
        made[label] = g.add("nodes", node)

    for clip, length in scene.clips().items():
        samplers: list[dict[str, Any]] = []
        channels: list[dict[str, Any]] = []
        for label in order:
            mover = scene.moving[label]
            moves = [m for m in mover.moves if m.clip == clip]
            if not moves:
                continue
            times = mover.key_times(clip, length)
            turns, offsets, sizes = (np.array(x) for x in zip(*(mover.pose(clip, t) for t in times)))
            for i in range(1, len(turns)):  # q and -q are the same turn: keep to the near one, so nothing spins the long way
                if turns[i] @ turns[i - 1] < 0.0:
                    turns[i] = -turns[i]
            at = g.accessor(times.astype(np.float32)[:, None], "SCALAR", 5126, bounds=True)
            tracks = []
            if any(m.degrees for m in moves):
                tracks.append(("rotation", turns, "VEC4"))
            if any(any(m.slide) for m in moves):
                tracks.append(("translation", rest[label] + offsets, "VEC3"))
            if any(m.scale != (1.0, 1.0, 1.0) for m in moves):
                tracks.append(("scale", sizes, "VEC3"))
            for path, values, kind in tracks:
                samplers.append({"input": at, "output": g.accessor(values.astype(np.float32), kind, 5126), "interpolation": "LINEAR"})
                channels.append({"sampler": len(samplers) - 1, "target": {"node": made[label], "path": path}})
        if channels:
            g.add("animations", {"name": clip, "samplers": samplers, "channels": channels})
    skins = [_skinned_node(g, bendy, name, made) for name in bendy.skins if bendy.parts[name].mesh.triangle_count] if bendy else []
    return [made[label] for label in order if not scene.moving[label].parent] + skins


def _build_gltf(scene: Scene, texture_limit: int | None, merge: bool = False) -> _Gltf:
    warm_textures(scene.materials())
    g = _Gltf(texture_limit)
    g.tree["scenes"][0]["nodes"] = _merged_nodes(g, scene) if merge else _separate_nodes(g, scene)
    if g.used:
        g.tree["extensionsUsed"] = sorted(g.used)
    if not g.tree["scenes"][0]["nodes"]:
        g.tree["scenes"][0].pop("nodes")
    return g


def write_glb(scene: Scene, path: Path, texture_limit: int | None = None, merge: bool = False) -> None:
    g = _build_gltf(scene, texture_limit, merge)
    chunks = []
    if g.blob:
        g.tree["buffers"] = [{"byteLength": len(g.blob)}]
        chunks = [(bytes(g.blob) + b"\0" * (-len(g.blob) % 4), b"BIN\0")]
    text = json.dumps(g.tree, separators=(",", ":")).encode()
    chunks.insert(0, (text + b" " * (-len(text) % 4), b"JSON"))
    body = b"".join(struct.pack("<I4s", len(data), tag) + data for data, tag in chunks)
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, 12 + len(body)) + body)


def draw_calls(path: Path) -> int:
    """Primitives an engine draws for a GLB, before any instancing of its own."""
    data = path.read_bytes()
    tree = json.loads(data[20 : 20 + struct.unpack_from("<I", data, 12)[0]])
    return sum(len(tree["meshes"][n["mesh"]]["primitives"]) for n in tree.get("nodes", []) if "mesh" in n)


def write_gltf(scene: Scene, path: Path, texture_limit: int | None = None, merge: bool = False) -> None:
    g = _build_gltf(scene, texture_limit, merge)
    if g.blob:
        g.tree["buffers"] = [{"byteLength": len(g.blob), "uri": "data:application/octet-stream;base64," + base64.b64encode(g.blob).decode()}]
    path.write_text(json.dumps(g.tree), encoding="utf-8")


# ---------------------------------------------------------------------------
# Plain mesh formats
# ---------------------------------------------------------------------------


def _merged(scene: Scene) -> tuple[np.ndarray, np.ndarray]:
    verts, faces, offset = [np.zeros((0, 3))], [np.zeros((0, 3), dtype=np.int64)], 0
    for _, mesh, _, m, _ in _placed(scene):
        f = mesh.faces if np.linalg.det(m[:3, :3]) >= 0 else mesh.faces[:, ::-1]
        verts.append(mesh.vertices @ m[:3, :3].T + m[:3, 3])
        faces.append(f + offset)
        offset += len(mesh.vertices)
    return np.vstack(verts), np.vstack(faces)


def write_stl(scene: Scene, path: Path) -> None:
    v, f = _merged(scene)
    tri = v.astype(np.float32)[f]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    rows = np.zeros(len(f), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rows["n"] = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    rows["v"] = tri
    path.write_bytes(b"Meshwork".ljust(80, b"\0") + struct.pack("<I", len(f)) + rows.tobytes())


def write_ply(scene: Scene, path: Path) -> None:
    v, f = _merged(scene)
    rows = np.zeros(len(f), dtype=[("k", "u1"), ("i", "<i4", 3)])
    rows["k"], rows["i"] = 3, f
    head = (
        f"ply\nformat binary_little_endian 1.0\nelement vertex {len(v)}\nproperty float x\nproperty float y\nproperty float z\n"
        f"element face {len(f)}\nproperty list uchar int vertex_indices\nend_header\n"
    )
    path.write_bytes(head.encode() + v.astype("<f4").tobytes() + rows.tobytes())


def _safe(name: str, used: set[str]) -> str:
    base = re.sub(r"\W", "_", name) or "part"
    base = f"_{base}" if base[0].isdigit() else base
    out, n = base, 1
    while out in used:
        n += 1
        out = f"{base}_{n}"
    used.add(out)
    return out


def write_obj(scene: Scene, path: Path) -> None:
    """OBJ with an MTL file and textures next to it."""
    lines, mtl, seen, used, offset = [f"mtllib {path.stem}.mtl"], [], {}, set(), 1
    for name, mesh, mat, m, tint in _placed(scene):
        if (id(mat), tint) not in seen:
            label = seen[id(mat), tint] = _safe(mat.name, used)
            r, g, b, a = (x * y for x, y in zip(mat.base_color, tint))
            maps = mat.get_texture_arrays()
            mtl += [f"newmtl {label}", f"Kd {r:.4f} {g:.4f} {b:.4f}", f"Ns {(1 - mat.roughness) ** 2 * 900:.1f}", f"Pm {mat.metallic:.3f}", f"Pr {mat.roughness:.3f}", f"d {a:.3f}"]
            if max(mat.emissive) > 0:
                mtl.append("Ke " + " ".join(f"{c * mat.emissive_strength:.4f}" for c in mat.emissive))
            if maps is not None:
                for key, pixels in zip(("map_Kd", None, "norm"), maps):
                    if key:
                        file = f"{path.stem}_{label}_{'color' if key == 'map_Kd' else 'normal'}.jpg"
                        (path.parent / file).write_bytes(_image_bytes(pixels, None, 93))
                        mtl.append(f"{key} {file}")
        pos, faces, normals, uvs, _ = _render_mesh(mesh, mat)
        world = pos @ m[:3, :3].T + m[:3, 3]
        n = normals @ np.linalg.inv(m[:3, :3])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)
        faces = faces if np.linalg.det(m[:3, :3]) >= 0 else faces[:, ::-1]
        lines += [f"o {name}", f"usemtl {seen[id(mat), tint]}"]
        lines += ["v %.7g %.7g %.7g" % tuple(p) for p in world.tolist()]
        lines += ["vt %.6g %.6g" % tuple(p) for p in uvs.tolist()]
        lines += ["vn %.5g %.5g %.5g" % tuple(p) for p in n.tolist()]
        lines += ["f %d/%d/%d %d/%d/%d %d/%d/%d" % (a, a, a, b, b, b, c, c, c) for a, b, c in (faces + offset).tolist()]
        offset += len(pos)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    path.with_suffix(".mtl").write_text("\n".join(mtl) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# 3D printing: 3MF (millimetres, Z up)
# ---------------------------------------------------------------------------


def write_3mf(scene: Scene, path: Path) -> None:
    colors: dict[str, int] = {}
    objects, items, ids = [], [], {}
    for name, mesh, mat, m, tint in _placed(scene):
        rgba = tuple(min(max(a * b, 0.0), 1.0) for a, b in zip(mat.base_color, tint))
        if (maps := mat.get_texture_arrays()) is not None:
            rgba = tuple(maps[0].reshape(-1, 3).mean(axis=0) / 255.0 * np.array(rgba[:3])) + rgba[3:]
        color = "#" + "".join(f"{round(float(c) * 255):02X}" for c in rgba)
        slot = colors.setdefault(color, len(colors))
        mirrored = bool(np.linalg.det(m[:3, :3]) < 0)
        if (key := (id(mesh), slot, mirrored)) not in ids:
            v, f = weld(mesh.vertices, mesh.faces)
            f = f[:, ::-1] if mirrored else f
            vs = "".join('<vertex x="%.7g" y="%.7g" z="%.7g"/>' % tuple(p) for p in (v * 1000.0).tolist())
            fs = "".join('<triangle v1="%d" v2="%d" v3="%d"/>' % tuple(t) for t in f.tolist())
            ids[key] = len(ids) + 2
            objects.append(f'<object id="{ids[key]}" type="model" name="{escape(name)}" pid="1" pindex="{slot}"><mesh><vertices>{vs}</vertices><triangles>{fs}</triangles></mesh></object>')
        t = _Z_UP @ m
        values = [*t[:3, :3].T.reshape(-1), *(t[:3, 3] * 1000.0)]  # row vectors, translation last
        items.append(f'<item objectid="{ids[key]}" transform="{" ".join(f"{x:.9g}" for x in values)}"/>')
    bases = "".join(f'<base name="color{i}" displaycolor="{c}"/>' for c, i in colors.items())
    model = (
        '<?xml version="1.0" encoding="UTF-8"?>\n<model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">'
        f'<resources><basematerials id="1">{bases}</basematerials>{"".join(objects)}</resources><build>{"".join(items)}</build></model>'
    )
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", '<?xml version="1.0" encoding="UTF-8"?>\n<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/></Types>')
        z.writestr("_rels/.rels", '<?xml version="1.0" encoding="UTF-8"?>\n<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>')
        z.writestr("3D/3dmodel.model", model)


# ---------------------------------------------------------------------------
# USDZ (Apple Quick Look, Omniverse, Blender)
# ---------------------------------------------------------------------------


def _vecs(arr: np.ndarray, spec: str = "%.6g") -> str:
    row = "(" + ", ".join([spec] * arr.shape[1]) + ")"
    return "[" + ", ".join(row % tuple(r) for r in arr.tolist()) + "]"


def write_usdz(scene: Scene, path: Path, texture_limit: int | None = 2048) -> None:
    files: dict[str, bytes] = {}
    mats, meshes, body, used = [], [], [], set()
    mat_names: dict[tuple, str] = {}
    mesh_names: dict[tuple, str] = {}

    def material(mat: Material, tint: tuple[float, ...]) -> str:
        if (key := (id(mat), tint)) in mat_names:
            return mat_names[key]
        name = mat_names[key] = _safe("M_" + mat.name, used)
        root = f"/Root/Materials/{name}"
        base = [a * b for a, b in zip(mat.base_color, tint)]
        base[:3] = _linear(base[:3])
        maps, glow = mat.get_texture_arrays(), max(mat.emissive) > 0
        inputs, nodes = [f"float inputs:clearcoat = {mat.clearcoat}", f"float inputs:clearcoatRoughness = {mat.clearcoat_roughness}", f"float inputs:ior = {mat.ior}"], ""
        if mat.transmission > 0 or base[3] < 1:
            inputs.append(f"float inputs:opacity = {0.15 if mat.transmission > 0 else base[3]:.4g}")
        if maps is None:
            inputs += [f"color3f inputs:diffuseColor = {tuple(round(c, 5) for c in base[:3])}", f"float inputs:metallic = {mat.metallic}", f"float inputs:roughness = {mat.roughness}"]
            if glow:
                inputs.append(f"color3f inputs:emissiveColor = {tuple(round(c * mat.emissive_strength, 4) for c in mat.emissive)}")
        else:
            nodes = 'def Shader "uv" { uniform token info:id = "UsdPrimvarReader_float2"\n string inputs:varname = "st"\n float2 outputs:result\n}\n'
            for tag, pixels, space, scale in (("color", maps[0], "sRGB", (*base[:3], 1)), ("orm", maps[1], "raw", (1, 1, 1, 1)), ("normal", maps[2], "raw", (2, 2, 2, 1))):
                file = f"textures/{name}_{tag}.jpg"
                files[file] = _image_bytes(pixels, texture_limit, 92)
                bias = "\n float4 inputs:bias = (-1, -1, -1, 0)" if tag == "normal" else ""
                nodes += (
                    f'def Shader "{tag}" {{ uniform token info:id = "UsdUVTexture"\n asset inputs:file = @{file}@\n float2 inputs:st.connect = <{root}/uv.outputs:result>\n'
                    f' token inputs:sourceColorSpace = "{space}"\n token inputs:wrapS = "repeat"\n token inputs:wrapT = "repeat"\n float4 inputs:scale = {tuple(scale)}{bias}\n'
                    " float3 outputs:rgb\n float outputs:g\n float outputs:b\n}\n"
                )
            inputs += [
                f"color3f inputs:diffuseColor.connect = <{root}/color.outputs:rgb>",
                f"float inputs:roughness.connect = <{root}/orm.outputs:g>",
                f"float inputs:metallic.connect = <{root}/orm.outputs:b>",
                f"normal3f inputs:normal.connect = <{root}/normal.outputs:rgb>",
            ]
            if glow:
                inputs.append(f"color3f inputs:emissiveColor.connect = <{root}/color.outputs:rgb>")
        mats.append(
            f'def Material "{name}" {{ token outputs:surface.connect = <{root}/surface.outputs:surface>\n'
            f'def Shader "surface" {{ uniform token info:id = "UsdPreviewSurface"\n' + "\n".join(inputs) + f"\n token outputs:surface\n}}\n{nodes}}}"
        )
        return name

    for name, mesh, mat, m, tint in _placed(scene):
        if (key := (id(mesh), id(mat))) not in mesh_names:
            mesh_names[key] = _safe("G_" + name, used)
            pos, faces, normals, uvs, colors = _render_mesh(mesh, mat)
            paint = "" if colors is None else f'color3f[] primvars:displayColor = {_vecs(np.clip(colors[:, :3], 0, 1) ** 2.2, "%.4g")} ( interpolation = "vertex" )\n'
            meshes.append(
                f'def Mesh "{mesh_names[key]}" {{\n uniform token subdivisionScheme = "none"\n float3[] extent = {_vecs(np.array([pos.min(0), pos.max(0)]))}\n'
                f" int[] faceVertexCounts = [{', '.join(['3'] * len(faces))}]\n int[] faceVertexIndices = [{', '.join(map(str, faces.reshape(-1).tolist()))}]\n"
                f' point3f[] points = {_vecs(pos)}\n normal3f[] normals = {_vecs(normals, "%.4g")} ( interpolation = "vertex" )\n'
                f' texCoord2f[] primvars:st = {_vecs(uvs, "%.5g")} ( interpolation = "vertex" )\n{paint}}}'
            )
        rows = ", ".join("(" + ", ".join(f"{x:.9g}" for x in r) + ")" for r in m.T.tolist())
        body.append(
            f'def Mesh "{_safe(name, used)}" ( prepend apiSchemas = ["MaterialBindingAPI"]\n prepend references = </Library/{mesh_names[key]}> ) {{\n'
            f' matrix4d xformOp:transform = ( {rows} )\n uniform token[] xformOpOrder = ["xformOp:transform"]\n rel material:binding = </Root/Materials/{material(mat, tint)}>\n}}'
        )
    usda = (
        '#usda 1.0\n( defaultPrim = "Root"\n metersPerUnit = 1\n upAxis = "Y" )\n'
        + 'def Xform "Root" ( kind = "component" ) {\ndef Scope "Materials" {\n' + "\n".join(mats) + "\n}\n" + "\n".join(body) + "\n}\n"
        + 'class "Library" {\n' + "\n".join(meshes) + "\n}\n"
    )
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as z:
        for file, data in [("model.usda", usda.encode()), *files.items()]:
            info = zipfile.ZipInfo(file, (2024, 1, 1, 0, 0, 0))
            pad = -(z.fp.tell() + 30 + len(file)) % 64  # USDZ needs file data on 64-byte boundaries
            if pad:
                pad += 64 if pad < 4 else 0
                info.extra = struct.pack("<HH", 0x1986, pad - 4) + b"\0" * (pad - 4)
            z.writestr(info, data)


# ---------------------------------------------------------------------------
# STEP AP214 (CAD): one faceted solid per closed shell, millimetres, Z up
# ---------------------------------------------------------------------------


def _step_faces(v: np.ndarray, f: np.ndarray) -> list[list[int]]:
    """Merge pairs of coplanar triangles into quads, which halves the size of flat and swept shapes."""
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    directed, face_of, start, uses = edge_groups(f)
    done = np.zeros(len(f), dtype=bool)
    out = []
    pairs = start[uses == 2]
    flat = np.einsum("ij,ij->i", n[face_of[pairs]], n[face_of[pairs + 1]]) > 1.0 - 1e-10
    for i in pairs[flat].tolist():
        a, b = int(face_of[i]), int(face_of[i + 1])
        if done[a] or done[b] or a == b:
            continue
        p, q = directed[i].tolist()
        ta, tb = f[a].tolist(), f[b].tolist()
        far_a, far_b = (next(x for x in t if x not in (p, q)) for t in (ta, tb))
        k = ta.index(far_a)
        quad = [far_a, ta[(k + 1) % 3], far_b, ta[(k + 2) % 3]]
        e = v[quad][[1, 2, 3, 0]] - v[quad]
        if len(set(quad)) == 4 and np.all(np.einsum("ij,j->i", np.cross(e, np.roll(e, -1, axis=0)), n[a]) > 0):
            done[a] = done[b] = True
            out.append(quad)
    return out + f[~done].tolist()


def write_step(scene: Scene, path: Path) -> None:
    rows: list[str] = []

    def put(text: str) -> int:
        rows.append(f"#{len(rows) + 1}={text};")
        return len(rows)

    def real(text: str) -> str:  # STEP reals always carry a decimal point
        return re.sub(r"(?<=[(,])(-?\d+)(E[+-]?\d+)?(?=[,)])", lambda m: f"{m[1]}.{m[2] or ''}", text)

    app = put("APPLICATION_CONTEXT('core data for automotive mechanical design processes')")
    put(f"APPLICATION_PROTOCOL_DEFINITION('international standard','automotive_design',2000,#{app})")
    pctx = put(f"PRODUCT_CONTEXT('',#{app},'mechanical')")
    dctx = put(f"PRODUCT_DEFINITION_CONTEXT('part definition',#{app},'design')")
    label = re.sub(r"[^\w .-]", "_", scene.name)
    prod = put(f"PRODUCT('{label}','{label}','',(#{pctx}))")
    put(f"PRODUCT_RELATED_PRODUCT_CATEGORY('part','',(#{prod}))")
    form = put(f"PRODUCT_DEFINITION_FORMATION('','',#{prod})")
    pdef = put(f"PRODUCT_DEFINITION('design','',#{form},#{dctx})")
    shape = put(f"PRODUCT_DEFINITION_SHAPE('','',#{pdef})")
    mm = put("(LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.))")
    rad = put("(NAMED_UNIT(*) PLANE_ANGLE_UNIT() SI_UNIT($,.RADIAN.))")
    ster = put("(NAMED_UNIT(*) SI_UNIT($,.STERADIAN.) SOLID_ANGLE_UNIT())")
    tol = put(f"UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-04),#{mm},'distance_accuracy_value','')")
    ctx = put(f"(GEOMETRIC_REPRESENTATION_CONTEXT(3) GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#{tol})) GLOBAL_UNIT_ASSIGNED_CONTEXT((#{mm},#{rad},#{ster})) REPRESENTATION_CONTEXT('',''))")
    solids, styles = [], []
    for name, mesh, mat, m, tint in _placed(scene):
        t = _Z_UP @ m
        v, f = weld((mesh.vertices @ t[:3, :3].T + t[:3, 3]) * 1000.0, mesh.faces, 6)
        f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]
        if np.linalg.det(t[:3, :3]) < 0:
            f = f[:, ::-1]
        if not len(f):
            continue
        r, g, b = (min(max(x * y, 0.0), 1.0) for x, y in zip(mat.base_color[:3], tint[:3]))
        style = None
        shells = face_shells(f)
        for s in range(int(shells.max()) + 1):
            sub = f[shells == s]
            tri = v[sub]
            if float(np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum()) == 0.0 or len(sub) < 4:
                continue
            ids = {int(k): put(real("CARTESIAN_POINT('',(%.9G,%.9G,%.9G))" % tuple(v[k]))) for k in np.unique(sub)}
            faces = []
            for loop in _step_faces(v, sub):
                p0, p1, p2 = v[loop[0]], v[loop[1]], v[loop[2]]
                n = np.cross(p1 - p0, p2 - p0)
                n, x = n / max(np.linalg.norm(n), 1e-30), (p1 - p0) / max(np.linalg.norm(p1 - p0), 1e-30)
                dn, dx = (put(real("DIRECTION('',(%.9G,%.9G,%.9G))" % tuple(d))) for d in (n, x))
                axis = put(f"AXIS2_PLACEMENT_3D('',#{ids[loop[0]]},#{dn},#{dx})")
                plane = put(f"PLANE('',#{axis})")
                poly = put(f"POLY_LOOP('',({','.join(f'#{ids[k]}' for k in loop)}))")
                bound = put(f"FACE_OUTER_BOUND('',#{poly},.T.)")
                faces.append(put(f"FACE_SURFACE('',(#{bound}),#{plane},.T.)"))
            shell = put(f"CLOSED_SHELL('',({','.join(f'#{x}' for x in faces)}))")
            solid = put(f"FACETED_BREP('{re.sub(chr(39), '', name)}',#{shell})")
            solids.append(solid)
            if style is None:
                col = put(real("COLOUR_RGB('',%.4G,%.4G,%.4G)" % (r, g, b)))
                fill = put(f"FILL_AREA_STYLE('',(#{put(f'FILL_AREA_STYLE_COLOUR({chr(39) * 2},#{col})')}))")
                side = put(f"SURFACE_SIDE_STYLE('',(#{put(f'SURFACE_STYLE_FILL_AREA(#{fill})')}))")
                style = put(f"PRESENTATION_STYLE_ASSIGNMENT((#{put(f'SURFACE_STYLE_USAGE(.BOTH.,#{side})')}))")
            styles.append(put(f"STYLED_ITEM('color',(#{style}),#{solid})"))
    if not solids:
        raise ValueError("STEP export needs at least one closed solid.")
    rep = put(f"FACETED_BREP_SHAPE_REPRESENTATION('{label}',({','.join(f'#{x}' for x in solids)}),#{ctx})")
    put(f"SHAPE_DEFINITION_REPRESENTATION(#{shape},#{rep})")
    put(f"MECHANICAL_DESIGN_GEOMETRIC_PRESENTATION_REPRESENTATION('',({','.join(f'#{x}' for x in styles)}),#{ctx})")
    head = (
        "ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION(('Meshwork faceted model'),'2;1');\n"
        f"FILE_NAME('{path.name}','2024-01-01T00:00:00',(''),(''),'Meshwork','Meshwork','');\nFILE_SCHEMA(('AUTOMOTIVE_DESIGN {{ 1 0 10303 214 1 1 1 1 }}'));\nENDSEC;\nDATA;\n"
    )
    path.write_text(head + "\n".join(rows) + "\nENDSEC;\nEND-ISO-10303-21;\n", encoding="ascii", errors="replace")


WRITERS = {
    ".glb": write_glb,
    ".gltf": write_gltf,
    ".obj": write_obj,
    ".stl": write_stl,
    ".ply": write_ply,
    ".3mf": write_3mf,
    ".usdz": write_usdz,
    ".step": write_step,
    ".stp": write_step,
}
