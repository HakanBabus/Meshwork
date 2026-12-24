"""GPU path tracer for final-quality images (`scene.photo`). Runs in OpenGL 4.3 compute, with no RTX or Blender needed."""

from __future__ import annotations

import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any, Sequence

import moderngl
import numpy as np
from PIL import Image

from ..core.math3d import Vec3Like, as_vec3, normalize
from ..core.mesh import MeshData
from ..materials.pbr import Material
from ..materials.procedural import warm_textures
from ..scene.scene import Scene
from .bvh import build_bvh, pack_nodes
from .context import get_context
from .denoise import Denoiser
from .environment import get_environment

_TILE = 256
_NO_EDGE = 0xFFFFFFFF

# Named camera directions, as (x, y, z) from the subject towards the camera.
VIEWS: dict[str, tuple[float, float, float]] = {
    "hero": (0.62, 0.36, 0.95),
    "hero_left": (-0.62, 0.36, 0.95),
    "low": (0.55, 0.10, 0.95),
    "rear": (-0.70, 0.40, -0.85),
    "front": (0.0, 0.10, 1.0),
    "side": (1.0, 0.10, 0.0),
    "top": (0.0, 1.0, 0.02),
}


def _oct_encode(n: np.ndarray) -> np.ndarray:
    n = n / np.maximum(np.abs(n).sum(-1, keepdims=True), 1e-12)
    xy = n[..., :2]
    folded = (1.0 - np.abs(xy[..., ::-1])) * np.where(xy >= 0.0, 1.0, -1.0)
    xy = np.where(n[..., 2:3] < 0.0, folded, xy)
    q = np.round(np.clip(xy, -1.0, 1.0) * 32767.0).astype(np.int64) & 0xFFFF
    packed = (q[..., 0] | (q[..., 1] << 16)).astype(np.uint32)
    return np.where(packed == _NO_EDGE, 0xFFFEFFFF, packed).astype(np.uint32)


def _hard_edges(pos: np.ndarray, angle_deg: float = 32.0) -> np.ndarray:
    """Per triangle edge, the packed bisector normal of a hard crease, or `_NO_EDGE`."""
    f = len(pos)
    fn = np.cross(pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0])
    fn = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-20)
    span = max(float(np.ptp(pos.reshape(-1, 3), axis=0).max()), 1e-9)
    q = np.round(pos.reshape(-1, 3) / span * 2e6).astype(np.int64)
    _, vid = np.unique(q.view(np.dtype((np.void, 24))).ravel(), return_inverse=True)
    vid = vid.reshape(f, 3)
    a, b = vid.ravel(), vid[:, [1, 2, 0]].ravel()
    key = np.minimum(a, b).astype(np.int64) * (int(vid.max()) + 1) + np.maximum(a, b)
    order = np.argsort(key, kind="stable")
    ks = key[order]
    start = np.nonzero(np.concatenate([[True], ks[1:] != ks[:-1]]))[0]
    pairs = start[np.diff(np.append(start, len(ks))) == 2]
    e0, e1 = order[pairs], order[pairs + 1]
    n0, n1 = fn[e0 // 3], fn[e1 // 3]
    dot = np.einsum("ij,ij->i", n0, n1)
    hard = (dot < math.cos(math.radians(angle_deg))) & (dot > -0.98)
    out = np.full(f * 3, _NO_EDGE, dtype=np.uint32)
    packed = _oct_encode(n0[hard] + n1[hard])
    out[e0[hard]] = packed
    out[e1[hard]] = packed
    return out.reshape(f, 3)


def _agx(x: np.ndarray, punch: float = 1.12, saturation: float = 1.18) -> np.ndarray:
    """AgX display transform (Troy Sobotka), using Benjamin Wrensch's polynomial fit."""
    m_in = np.array([[0.842479062, 0.0784335999, 0.0792237451], [0.0423282422, 0.878468636, 0.0791661274], [0.0423756549, 0.0784336, 0.879142973]], np.float32)
    m_out = np.array([[1.19687900, -0.0980208811, -0.0990297440], [-0.0528968517, 1.15190312, -0.0989611768], [-0.0529716355, -0.0980434501, 1.15107367]], np.float32)
    v = np.log2(np.maximum(x @ m_in.T, 1e-10))
    v = (np.clip(v, -12.47393, 4.026069) + 12.47393) / 16.5
    v2 = v * v
    v4 = v2 * v2
    v = 15.5 * v4 * v2 - 40.14 * v4 * v + 31.96 * v4 - 6.868 * v2 * v + 0.4298 * v2 + 0.1191 * v - 0.00232
    v = np.maximum(v, 0.0) ** punch
    luma = (v @ np.array([0.2126, 0.7152, 0.0722], np.float32))[..., None]
    return np.clip((luma + (v - luma) * saturation) @ m_out.T, 0.0, 1.0)


def _blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Wide Gaussian blur, done on a reduced copy when the radius is large."""
    n = max(int(sigma / 3.0), 1)
    h, w = img.shape[:2]
    small = np.pad(img, ((0, -h % n), (0, -w % n), (0, 0)), mode="edge")
    small = _shrink(small, n)
    s = sigma / n
    r = int(3.0 * s + 0.5)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / s) ** 2)
    k = (k / k.sum()).astype(np.float32)
    for axis in (0, 1):
        pad = [(r, r) if a == axis else (0, 0) for a in range(3)]
        wide = np.pad(small, pad, mode="symmetric" if r <= small.shape[axis] else "edge")
        small = sum(k[i] * wide.take(range(i, i + small.shape[axis]), axis=axis) for i in range(2 * r + 1))
    if n == 1:
        return small
    y, x = (np.clip((np.arange(m) + 0.5) / n - 0.5, 0, c - 1) for m, c in ((h, small.shape[0]), (w, small.shape[1])))
    y0, x0 = y.astype(int), x.astype(int)
    fy, fx = (y - y0).astype(np.float32)[:, None, None], (x - x0).astype(np.float32)[None, :, None]
    y1, x1 = np.minimum(y0 + 1, small.shape[0] - 1), np.minimum(x0 + 1, small.shape[1] - 1)
    rows = small[y0] * (1 - fy) + small[y1] * fy
    return rows[:, x0] * (1 - fx) + rows[:, x1] * fx


def _shrink(img: np.ndarray, n: int) -> np.ndarray:
    h, w, c = img.shape
    return img.reshape(h // n, n, w // n, n, c).mean(axis=(1, 3))


def _to_display(hdr: np.ndarray, exposure: float, bloom: float, supersample: int = 1) -> Image.Image:
    """Tone-map, then shrink. Averaging after the tone curve is what keeps bright highlight edges smooth."""
    img = hdr.astype(np.float32) * np.float32(exposure)
    if bloom > 0.0:
        bright = _shrink(np.minimum(np.maximum(img - 1.2, 0.0), 30.0), supersample)
        h = bright.shape[0]
        glow = sum(bloom * k * _blur(bright, h / d) for d, k in ((220, 0.5), (70, 0.3), (24, 0.2)))
        img += glow.repeat(supersample, axis=0).repeat(supersample, axis=1)
    rows = max(img.shape[0] // supersample // 8, 1) * supersample
    with ThreadPoolExecutor() as pool:
        out = np.concatenate(list(pool.map(lambda y: _shrink(_agx(img[y : y + rows]), supersample), range(0, img.shape[0], rows))))
    out = out + (np.random.default_rng(0).random(out.shape[:2] + (1,)) - 0.5) / 255.0  # dither, so gradients do not band
    return Image.fromarray((np.clip(out, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8))


@dataclass
class _Upload:
    buffers: list[Any]
    env: Any
    env_size: tuple[int, int]
    tlas_root: int
    tlas_count: int
    lights: int
    transparent: bool

    def release(self) -> None:
        for b in self.buffers:
            b.release()
        self.env.release()


class PathTracer:
    """Owns the compute program. Use the `render_photo` helper unless you need raw HDR buffers."""

    def __init__(self) -> None:
        self.ctx = get_context()
        if self.ctx.version_code < 430:
            raise RuntimeError(
                f"Photo rendering needs OpenGL 4.3 compute shaders; this GPU offers {self.ctx.version_code / 100:.1f}. "
                "Use mode='pbr' for the raster preview instead."
            )
        src = resources.files("meshwork.render").joinpath("shaders/pathtrace.glsl").read_text(encoding="utf-8")
        self.program = self.ctx.compute_shader(src)
        self.denoiser = Denoiser(self.ctx)

    def _set(self, name: str, value: Any) -> None:
        if name in self.program:
            self.program[name].value = value

    # ------------------------------------------------------------ scene upload
    def _upload(self, scene: Scene, env_name: str, hide: Sequence[str] | None, solo: Sequence[str] | None) -> _Upload:
        hidden = set().union(*scene.match_names(hide)) if hide else set()
        only = set().union(*scene.match_names(solo)) if solo else None

        def visible(name: str) -> bool:
            return name not in hidden and (only is None or name in only)

        draws: list[tuple[MeshData, Material, np.ndarray, np.ndarray]] = []
        for name, part in scene.parts.items():
            if visible(name) and part.mesh.triangle_count:
                draws.append((part.mesh, part.material, part.transform[None], np.ones((1, 4))))
        for name, grp in scene.instances.items():
            if not visible(name) or not grp.transforms:
                continue
            tint = np.asarray(grp.colors) if grp.colors is not None else np.ones((len(grp.transforms), 4))
            for piece in grp.pieces:
                if piece.mesh.triangle_count:
                    draws.append((piece.mesh, piece.material, np.asarray(grp.transforms), tint))

        nodes: list[np.ndarray] = []
        tris: list[np.ndarray] = []
        attrs: list[np.ndarray] = []
        texels: list[np.ndarray] = []
        mats: list[np.ndarray] = []
        mat_ids: dict[int, int] = {}
        tex_ids: dict[tuple[int, ...], tuple[int, int, int]] = {}
        emission: list[np.ndarray] = []
        n_nodes = n_tris = n_tex = 0
        transparent = False
        inst_rows: list[np.ndarray] = []
        world_min: list[np.ndarray] = []
        world_max: list[np.ndarray] = []
        lights: list[np.ndarray] = []

        draws = list(draws)
        warm_textures(mat for _, mat, _, _ in draws)
        for mesh, mat, xf, tint in draws:
            verts, faces, normals, uvs, vcol = mesh.prepare_for_render()
            if len(faces) == 0:
                continue
            # --- material
            if id(mat) not in mat_ids:
                tex = (0, 0, 0)
                flags = 2 if mat.use_vertex_colors and vcol is not None else 0
                arrays = mat.get_texture_arrays()
                mean = np.ones(3)
                if arrays is not None:
                    flags |= 1
                    key = tuple(id(a) for a in arrays)
                    if key not in tex_ids:
                        alb, mr, nor = arrays
                        h, w = alb.shape[:2]
                        data = np.zeros((h, w, 8), dtype=np.uint8)
                        data[..., 0:3] = alb
                        data[..., 3] = mr[..., 1]
                        data[..., 4:6] = nor[..., :2]
                        data[..., 6] = mr[..., 2]
                        texels.append(data.reshape(-1))
                        tex_ids[key] = (n_tex, w, h)
                        n_tex += w * h * 2
                    tex = tex_ids[key]
                    mean = ((arrays[0].reshape(-1, 3)[::7] / 255.0) ** 2.2).mean(axis=0)
                em = np.maximum(np.asarray(mat.emissive, dtype=np.float64), 0.0) ** 1.8 * 3.2 * mat.emissive_strength
                emission.append(em * mean)
                row = np.zeros(24, dtype=np.float32)
                row[0:4] = mat.base_color
                row[4:7] = em
                row[8:12] = (mat.metallic, mat.roughness, mat.transmission, mat.ior)
                row[12:15] = (mat.clearcoat, mat.clearcoat_roughness, mat.normal_strength)
                row[16:18] = mat.uv_tiling
                row.view(np.int32)[20:24] = (*tex, flags)
                mat_ids[id(mat)] = len(mats)
                mats.append(row)
                transparent |= mat.transmission > 0.01 or mat.base_color[3] < 0.99
            mid = mat_ids[id(mat)]

            # --- bottom-level geometry
            pos = verts[faces].astype(np.float64)
            nmin, nmax, first, count, order = build_bvh(pos.min(axis=1), pos.max(axis=1))
            root = n_nodes
            nodes.append(pack_nodes(nmin, nmax, first, count, n_nodes, n_tris))
            n_nodes += len(nmin)
            p = pos[order]
            f = faces[order]
            tri = np.zeros((len(f), 12), dtype=np.float32)
            tri[:, 0:3] = p[:, 0]
            tri[:, 4:7] = p[:, 1] - p[:, 0]
            tri[:, 8:11] = p[:, 2] - p[:, 0]
            tris.append(tri)
            att = np.zeros((len(f), 20), dtype=np.uint32)
            att[:, 0:3] = _oct_encode(normals[f].astype(np.float64))
            if vcol is not None:
                q = np.clip(vcol * 255.0 + 0.5, 0, 255).astype(np.uint8)
                att[:, 4:7] = np.ascontiguousarray(q[f]).view(np.uint32)[..., 0]
            att[:, 8:14] = np.ascontiguousarray(uvs[f].reshape(-1, 6).astype(np.float32)).view(np.uint32)
            att[:, 16:19] = _hard_edges(p)
            attrs.append(att)
            n_tris += len(f)

            # --- instances
            m = np.asarray(xf, dtype=np.float64)
            inv = np.linalg.inv(m)
            k = len(m)
            rows = np.zeros((k, 32), dtype=np.float32)
            rows[:, 0:12] = inv[:, :3, :].reshape(k, 12)
            rows[:, 12:24] = m[:, :3, :].reshape(k, 12)
            rows.view(np.uint32)[:, 24] = root
            rows.view(np.uint32)[:, 25] = mid
            span = np.linalg.norm(nmax[0] - nmin[0])
            rows[:, 26] = 0.012 * span * np.cbrt(np.abs(np.linalg.det(m[:, :3, :3])))  # widest edge rounding that suits this part
            rows[:, 28:32] = tint
            inst_rows.append(rows)
            c = (nmin[0] + nmax[0]) * 0.5
            e = (nmax[0] - nmin[0]) * 0.5
            wc = np.einsum("nij,j->ni", m[:, :3, :3], c) + m[:, :3, 3]
            we = np.einsum("nij,j->ni", np.abs(m[:, :3, :3]), e)
            pad = 1e-6 * (np.abs(wc) + we) + 1e-9
            world_min.append(wc - we - pad)
            world_max.append(wc + we + pad)

            # --- mesh lights
            if emission[mid].max() > 0.0 and k * len(f) <= 400_000:
                wp = np.einsum("nij,tcj->ntci", m[:, :3, :3], p) + m[:, None, None, :3, 3]
                wp = wp.reshape(-1, 3, 3)
                area = 0.5 * np.linalg.norm(np.cross(wp[:, 1] - wp[:, 0], wp[:, 2] - wp[:, 0]), axis=1)
                ok = area > 1e-12
                row = np.zeros((int(ok.sum()), 16), dtype=np.float32)
                row[:, 0:3] = wp[ok, 0]
                row[:, 4:7] = wp[ok, 1] - wp[ok, 0]
                row[:, 7] = area[ok]
                row[:, 8:11] = wp[ok, 2] - wp[ok, 0]
                row[:, 12:15] = emission[mid]
                row[:, 15] = mid
                lights.append(row)

        # --- top level
        env = get_environment(env_name)
        if inst_rows:
            wmin, wmax = np.vstack(world_min), np.vstack(world_max)
            nmin, nmax, first, count, order = build_bvh(wmin, wmax, leaf_size=1)
            tlas_root = n_nodes
            nodes.append(pack_nodes(nmin, nmax, first, count, n_nodes, 0))
            inst = np.vstack(inst_rows)[order]
        else:
            tlas_root, inst = 0, np.zeros((0, 32), dtype=np.float32)

        light_rows = np.vstack(lights) if lights else np.zeros((0, 16), dtype=np.float32)
        if len(light_rows):
            power = light_rows[:, 12:15] @ np.array([0.2126, 0.7152, 0.0722]) * light_rows[:, 7].astype(np.float64)
            total = float(power.sum())
            for mid in np.unique(light_rows[:, 15].astype(int)):
                mats[mid][7] = float(emission[mid] @ np.array([0.2126, 0.7152, 0.0722])) / total
            light_rows[:, 3] = np.cumsum(power) / total
            light_rows[:, 11] = power / total
            light_rows[-1, 3] = 1.0

        # --- environment and its importance table
        rad = env.radiance
        h, w, _ = rad.shape
        weight = rad @ np.array([0.2126, 0.7152, 0.0722]) * np.sin((np.arange(h) + 0.5) / h * np.pi)[:, None] + 1e-7
        row_sum = weight.sum(axis=1)
        cdf = np.concatenate([np.cumsum(row_sum) / row_sum.sum(), (np.cumsum(weight, axis=1) / row_sum[:, None]).ravel()])
        tex_env = self.ctx.texture((w, h), 3, rad.tobytes(), dtype="f4")
        tex_env.filter = (moderngl.LINEAR, moderngl.LINEAR)
        tex_env.repeat_y = False

        def buf(parts: list[np.ndarray] | np.ndarray, width: int, dtype: Any) -> Any:
            arr = np.concatenate(parts) if isinstance(parts, list) and parts else parts
            if len(arr) == 0:
                arr = np.zeros(width, dtype=dtype)
            return self.ctx.buffer(np.ascontiguousarray(arr).tobytes())

        buffers = [
            buf(nodes, 8, np.float32),
            buf(tris, 12, np.float32),
            buf(attrs, 20, np.uint32),
            buf(inst, 32, np.float32),
            buf(np.stack(mats) if mats else np.zeros((0, 24), dtype=np.float32), 24, np.float32),
            buf(texels, 8, np.uint8),
            buf(cdf.astype(np.float32), 1, np.float32),
            buf(light_rows, 16, np.float32),
        ]
        return _Upload(buffers, tex_env, (w, h), tlas_root, len(inst), len(light_rows), transparent)

    # ------------------------------------------------------------ rendering
    def render(
        self,
        scene: Scene,
        shots: Sequence[dict[str, Any]],
        size: tuple[int, int],
        samples: int,
        lighting: str,
        *,
        bounces: int = 8,
        ground: bool = True,
        bevel: float | None = None,
        denoise: bool = True,
        exposure: float = 1.0,
        hide: Sequence[str] | None = None,
        solo: Sequence[str] | None = None,
        supersample: int = 2,
    ) -> list[Image.Image]:
        """Render every camera in `shots` (`eye`, `target`, `fov`, optional `up`, `ortho_half_h`, `aperture`, `focus`).

        `samples` counts rays per output pixel; they are spread over a `supersample` x `supersample` finer grid.
        """
        samples = max(int(samples) // supersample**2, 4)
        env = get_environment(lighting)
        up_data = self._upload(scene, lighting, hide, solo)
        w, h = size[0] * supersample, size[1] * supersample
        bmin, bmax = scene.bounds()
        radius = max(float(np.linalg.norm(bmax - bmin)) * 0.5, 1e-3)
        centre = (bmin + bmax) * 0.5
        images = [self.ctx.texture((w, h), 4, dtype="f4") for _ in range(3)]
        out: list[Image.Image] = []
        try:
            for i, b in enumerate(up_data.buffers):
                b.bind_to_storage_buffer(i)
            for i, tex in enumerate(images):
                tex.bind_to_image(i, read=True, write=True)
            up_data.env.use(0)
            self._set("u_env", 0)
            self._set("u_env_size", up_data.env_size)
            self._set("u_size", (w, h))
            self._set("u_bounces", int(bounces))
            self._set("u_tlas_root", up_data.tlas_root)
            self._set("u_tlas_count", up_data.tlas_count)
            self._set("u_light_count", up_data.lights)
            self._set("u_has_transparent", int(up_data.transparent))
            self._set("u_ground", int(ground))
            self._set("u_ground_y", float(bmin[1]) - 2e-5 * radius)
            self._set("u_floor", (*env.floor, env.floor_roughness))
            self._set("u_stage", (float(centre[0]), float(centre[2]), radius * 2.0, 4.5))
            self._set("u_backdrop", int(env.backdrop is not None))
            if env.backdrop is not None:
                self._set("u_back_horizon", env.backdrop[0])
                self._set("u_back_zenith", env.backdrop[1])
            self._set("u_bevel", min(radius * 0.004, 0.02) if bevel is None else float(bevel))
            self._set("u_eps", max(radius, float(np.abs(centre).max())) * 1.5e-5)

            for shot in shots:
                for tex in images:
                    tex.write(np.zeros((h, w, 4), dtype=np.float32).tobytes())
                eye, target = as_vec3(shot["eye"]), as_vec3(shot["target"])
                fwd = normalize(target - eye)
                up = as_vec3(shot.get("up", (0.0, 1.0, 0.0)))
                if abs(float(fwd @ normalize(up))) > 0.999:
                    up = np.array([0.0, 0.0, -1.0])
                right = normalize(np.cross(fwd, up))
                self._set("u_eye", tuple(eye))
                self._set("u_forward", tuple(fwd))
                self._set("u_right", tuple(right))
                self._set("u_up", tuple(np.cross(right, fwd)))
                half = shot.get("ortho_half_h")
                t = float(half) if half else math.tan(math.radians(float(shot.get("fov", 32.0))) * 0.5)
                self._set("u_tan", (t * w / h, t))
                self._set("u_ortho", int(bool(half)))
                self._set("u_aperture", float(shot.get("aperture", 0.0)))
                self._set("u_focus", float(shot.get("focus") or np.linalg.norm(target - eye)))
                tile, slowest = 64, 0.0
                for s in range(samples):
                    self._set("u_frame", s)
                    for y in range(0, h, tile):
                        for x in range(0, w, tile):
                            self._set("u_offset", (x, y))
                            self.program.run(tile // 8, tile // 8, 1)
                            if s == 0:  # the OS kills a GPU job after about 2 s, so size tiles from the slowest one
                                t0 = time.perf_counter()
                                self.ctx.finish()
                                slowest = max(slowest, time.perf_counter() - t0)
                    self.ctx.memory_barrier()
                    self.ctx.finish()
                    if s == 0:
                        while tile < _TILE and slowest < 0.06:
                            tile, slowest = tile * 2, slowest * 4

                if denoise:
                    color = self.denoiser.run(*images, samples)
                    up_data.env.use(0)
                else:
                    color = np.frombuffer(images[0].read(), dtype=np.float32).reshape(h, w, 4)[..., :3] / samples
                bloom = float(shot.get("bloom", env.bloom))
                out.append(_to_display(color, env.exposure * exposure * float(shot.get("exposure", 1.0)), bloom, supersample))
        finally:
            up_data.release()
            for tex in images:
                tex.release()
        return out


_TRACER: PathTracer | None = None


def get_tracer() -> PathTracer:
    global _TRACER
    if _TRACER is None:
        _TRACER = PathTracer()
    return _TRACER


def frame_subject(
    scene: Scene, view: str | Vec3Like, fov: float, aspect: float, focus: str | None = None, margin: float = 1.12
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(eye, target)` that fits the bounding box of the scene, or of `focus`, tightly in frame."""
    if focus:
        parts, groups = scene.match_names(focus.split(".", 1)[0])
        boxes = [scene.parts[n].world_bounds() for n in parts]
        if not boxes and groups:
            grp = scene.instances[groups[0]]
            lo, hi = grp.template_bounds()
            corners = np.array([[x, y, z, 1.0] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
            world = (corners @ grp.transforms[0].T)[:, :3]
            boxes = [(world.min(axis=0), world.max(axis=0))]
        if not boxes:
            raise KeyError(f"No part or instance group matches '{focus}'.")
        lo, hi = np.min([b[0] for b in boxes], axis=0), np.max([b[1] for b in boxes], axis=0)
    else:
        lo, hi = scene.bounds()
    if isinstance(view, str) and view not in VIEWS:
        raise ValueError(f"Unknown view '{view}'. Use one of: {', '.join(VIEWS)}")
    d = normalize(as_vec3(VIEWS[view] if isinstance(view, str) else view))
    centre = (lo + hi) * 0.5
    up = np.array([0.0, 1.0, 0.0]) if abs(d[1]) < 0.99 else np.array([0.0, 0.0, -1.0])
    right = normalize(np.cross(-d, up))
    upv = np.cross(right, -d)
    pts = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]) - centre
    tv = math.tan(math.radians(fov) * 0.5) / margin
    th = tv * aspect
    # Slide the camera so the projected box is centred, then back off until every corner fits.
    target = np.zeros(3)
    dist = 0.0
    for _ in range(8):
        q = pts - target
        depth = q @ d
        dist = float(np.max(np.maximum(np.abs(q @ right) / th, np.abs(q @ upv) / tv) + depth))
        sx, sy = (q @ right) / (dist - depth), (q @ upv) / (dist - depth)
        target = target + (right * (sx.max() + sx.min()) + upv * (sy.max() + sy.min())) * 0.5 * dist
    return centre + target + d * dist, centre + target


def clear_view(scene: Scene, focus: str, view: str = "hero", fov: float = 30.0, aspect: float = 1.6, margin: float = 1.12, from_front: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Like `frame_subject`, but picks the first camera side from which `focus` is not hidden by something else.

    `from_front` keeps the camera on the open side of a room.
    """
    parts, _ = scene.match_names(focus.split(".", 1)[0])
    first = frame_subject(scene, view, fov, aspect, focus, margin)
    if not parts:
        return first
    wanted = set(parts)
    points, corners = [], []
    for name in parts[:: max(len(parts) // 6, 1)][:6]:
        v = scene.parts[name].world_mesh().vertices
        points += [v[len(v) // 3], v[len(v) * 2 // 3]]
    for name, part in scene.parts.items():
        if name not in wanted and part.mesh.triangle_count:
            m = part.world_mesh()
            corners.append(m.vertices[m.faces])
    others = np.concatenate(corners).astype(np.float32) if corners else np.zeros((0, 3, 3), dtype=np.float32)
    a, e1, e2 = others[:, 0], others[:, 1] - others[:, 0], others[:, 2] - others[:, 0]

    def blocked(eye: np.ndarray, p: np.ndarray) -> bool:
        d = (p - eye).astype(np.float32)
        h = np.cross(d, e2)
        det = np.einsum("ij,ij->i", e1, h)
        inv = 1.0 / np.where(np.abs(det) > 1e-14, det, np.inf)
        s = eye.astype(np.float32) - a
        u = np.einsum("ij,ij->i", s, h) * inv
        q = np.cross(s, e1)
        v = (q @ d) * inv
        t = np.einsum("ij,ij->i", e2, q) * inv
        return bool(np.any((u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-4) & (t < 0.995)))

    best, score = first, -1.0
    sides = ["hero", "hero_left", "front", (0.3, 0.9, 0.5)]
    if not from_front:
        sides[3:3] = ["side", (-1.0, 0.25, 0.1), "rear"]
    for candidate in (view, *(s for s in sides if s != view)):
        eye, target = frame_subject(scene, candidate, fov, aspect, focus, margin)
        seen = sum(not blocked(eye, p) for p in points) / len(points)
        if seen > score + 0.15:
            best, score = (eye, target), seen
        if seen > 0.8:
            break
    return best


def render_photo(
    scene: Scene,
    path: str | Path,
    view: str | Vec3Like = "hero",
    lighting: str = "studio",
    resolution: tuple[int, int] = (1600, 1000),
    samples: int = 96,
    eye: Vec3Like | None = None,
    target: Vec3Like | None = None,
    fov: float = 30.0,
    focus: str | None = None,
    zoom: float = 1.0,
    fstop: float | None = None,
    exposure: float = 1.0,
    ground: bool | None = None,
    bevel: float | None = None,
    bounces: int = 8,
    hide: Sequence[str] | None = None,
    solo: Sequence[str] | None = None,
    denoise: bool = True,
) -> Path:
    """Path-trace one finished image. With no `eye`, the camera frames the scene (or `focus`) automatically."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    w, h = int(resolution[0]), int(resolution[1])
    if eye is None:
        eye, target = clear_view(scene, focus, view, fov, w / h) if focus and isinstance(view, str) else frame_subject(scene, view, fov, w / h, focus)
        eye = target + (eye - target) / max(float(zoom), 0.05)
    elif target is None:
        target = np.mean(scene.bounds(), axis=0)
    shot: dict[str, Any] = {"eye": eye, "target": target, "fov": fov}
    if fstop:
        # Full-frame sensor, 24 mm tall. Small subjects are treated as if photographed at 1:1 scale.
        focal = 0.012 / math.tan(math.radians(fov) * 0.5)
        shot["aperture"] = focal / float(fstop) * 0.5
    t0 = time.perf_counter()
    images = get_tracer().render(
        scene,
        [shot],
        (w, h),
        int(samples),
        lighting,
        bounces=bounces,
        ground=True if ground is None else ground,
        bevel=bevel,
        denoise=denoise,
        exposure=exposure,
        hide=hide,
        solo=solo,
    )
    images[0].save(out, quality=94)
    scene.metadata["last_photo"] = {"seconds": round(time.perf_counter() - t0, 2), "samples": samples}
    return out
