"""High-detail geometric primitives with built-in bevels, smooth normals, and semantic sockets."""

from __future__ import annotations

import math

import numpy as np

from ..core.mesh import MeshData, make_socket
from ..core.profiles import Profile2D


def _positive(shape: str, **sizes: float) -> None:
    """Refuse sizes that would make an inverted, flat, or empty mesh."""
    for name, value in sizes.items():
        if not (math.isfinite(value) and value > 0.0):
            raise ValueError(f"{shape}: {name} must be a positive number, got {value}. To mirror a part use mesh.mirror(axis).")


def _cap_ring_grid(
    rings_xy: list[np.ndarray],
    ys: list[float],
    close_bottom: bool = True,
    close_top: bool = True,
    crease_angle: float = 38.0,
    uv_mode: str = "box",
    tips: tuple[float, float] | None = None,
) -> MeshData:
    """Stitch concentric 2D rings stacked at heights `ys` into a clean watertight MeshData.

    `tips` are the heights of the two closing points, when they are not level with the end rings.
    """
    tips = tips or (ys[0], ys[-1])
    n_rings = len(rings_xy)
    m = len(rings_xy[0])
    verts = []
    for ring, y in zip(rings_xy, ys):
        pts = np.column_stack([ring[:, 0], np.full(m, y, dtype=np.float64), ring[:, 1]])
        verts.append(pts)
    verts_arr = np.vstack(verts)
    faces = []

    for r in range(n_rings - 1):
        b0 = r * m
        b1 = (r + 1) * m
        for j in range(m):
            jn = (j + 1) % m
            faces.append([b0 + j, b1 + j, b1 + jn])
            faces.append([b0 + j, b1 + jn, b0 + jn])

    if close_bottom:
        c_idx = len(verts_arr)
        cx, cz = rings_xy[0].mean(axis=0)
        verts_arr = np.vstack([verts_arr, [[cx, tips[0], cz]]])
        for j in range(m):
            jn = (j + 1) % m
            faces.append([c_idx, j, jn])

    if close_top:
        c_idx = len(verts_arr)
        cx, cz = rings_xy[-1].mean(axis=0)
        top_base = (n_rings - 1) * m
        verts_arr = np.vstack([verts_arr, [[cx, tips[1], cz]]])
        for j in range(m):
            jn = (j + 1) % m
            faces.append([c_idx, top_base + jn, top_base + j])

    mesh = MeshData(
        vertices=verts_arr,
        faces=np.asarray(faces, dtype=np.int32),
        crease_angle=crease_angle,
        uv_mode=uv_mode,
    ).fix_winding()
    return mesh


def box(
    width: float = 1.0,
    height: float = 1.0,
    depth: float = 1.0,
    bevel: float = 0.0,
    bevel_segs: int = 2,
    center: bool = True,
) -> MeshData:
    """Box primitive along (X=width, Y=height, Z=depth) with clean zero-degenerate 3D edge bevels."""
    w, h, d = float(width), float(height), float(depth)
    _positive("box", width=w, height=h, depth=d)
    if bevel <= 1e-7:
        corners = np.array([[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)]) * [w, h, d]
        quads = ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))
        mesh = MeshData(corners, np.array([t for a, b, c, e in quads for t in ((a, b, c), (a, c, e))]), crease_angle=35.0)
        if not center:
            mesh = mesh.translate(0.0, h * 0.5, 0.0)
        return mesh

    r = min(float(bevel), w * 0.45, h * 0.45, d * 0.45)
    segs = max(int(bevel_segs), 1)
    cs = max(segs + 1, 2)
    # Build exact 4*cs corner-arc vertices so each corner maps cleanly to 1 flat inner corner vertex!
    hw_in = max(w * 0.5 - r, 1e-5)
    hh_in = max(d * 0.5 - r, 1e-5)
    corner_specs = [
        (hw_in, -hh_in, -math.pi * 0.5, 0.0),
        (hw_in, hh_in, 0.0, math.pi * 0.5),
        (-hw_in, hh_in, math.pi * 0.5, math.pi),
        (-hw_in, -hh_in, math.pi, math.pi * 1.5),
    ]
    clamped_list = []
    radial_list = []
    for cx, cz, a0, a1 in corner_specs:
        ang = np.linspace(a0, a1, cs, endpoint=True)
        clamped_list.append(np.tile([[cx, cz]], (cs, 1)))
        radial_list.append(np.column_stack([r * np.cos(ang), r * np.sin(ang)]))
    clamped = np.vstack(clamped_list)  # (4*cs, 2)
    radial = np.vstack(radial_list)    # (4*cs, 2)
    m = len(clamped)

    y0 = -h * 0.5 if center else 0.0
    y1 = h * 0.5 if center else h

    # Only generate strictly non-degenerate bevel rings (shrink > 0): i = 1..segs on bottom, 0..segs-1 on top!
    rings_xy: list[np.ndarray] = []
    ys: list[float] = []
    for i in range(1, segs + 1):
        a = -math.pi * 0.5 + (math.pi * 0.5) * (i / segs)
        rings_xy.append(clamped + radial * math.cos(a))
        ys.append(y0 + r * (1.0 + math.sin(a)))
    for i in range(0, segs):
        a = (math.pi * 0.5) * (i / segs)
        y_cur = (y1 - r) + r * math.sin(a)
        # Skip duplicate ring when bevel spans full half-height (y_cur == ys[-1])
        if i == 0 and abs(y_cur - ys[-1]) < 1e-7:
            continue
        rings_xy.append(clamped + radial * math.cos(a))
        ys.append(y_cur)

    verts_list = [np.column_stack([ring[:, 0], np.full(m, yv), ring[:, 1]]) for ring, yv in zip(rings_xy, ys)]
    n_rings = len(rings_xy)
    faces: list[list[int]] = []

    # Side & bevel wall quads
    for ri in range(n_rings - 1):
        b0 = ri * m
        b1 = (ri + 1) * m
        for j in range(m):
            jn = (j + 1) % m
            faces.append([b0 + j, b1 + j, b1 + jn])
            faces.append([b0 + j, b1 + jn, b0 + jn])

    # Exact 4-vertex flat inner bottom & top caps (ZERO collapsed micro-corners, ZERO zero-area tris!)
    inner_4 = np.array([[hw_in, -hh_in], [hw_in, hh_in], [-hw_in, hh_in], [-hw_in, -hh_in]], dtype=np.float64)
    bot_4_idx = n_rings * m
    top_4_idx = bot_4_idx + 4
    verts_list.append(np.column_stack([inner_4[:, 0], np.full(4, y0), inner_4[:, 1]]))
    verts_list.append(np.column_stack([inner_4[:, 0], np.full(4, y1), inner_4[:, 1]]))

    # Bottom flat quad (outward -Y) + fan from each inner corner to its corner arc + side bevel strips
    faces.append([bot_4_idx + 0, bot_4_idx + 1, bot_4_idx + 2])
    faces.append([bot_4_idx + 0, bot_4_idx + 2, bot_4_idx + 3])
    for ci in range(4):
        c_next = (ci + 1) % 4
        arc_start = ci * cs
        # Corner fan connecting inner corner ci to arc vertices [arc_start .. arc_start + cs - 1]
        for k in range(cs - 1):
            faces.append([bot_4_idx + ci, arc_start + k, arc_start + k + 1])
        # Flat bevel edge quad between corner ci's last arc vertex and corner c_next's first arc vertex
        v_end = arc_start + cs - 1
        v_nxt = c_next * cs
        faces.append([bot_4_idx + ci, v_end, v_nxt])
        faces.append([bot_4_idx + ci, v_nxt, bot_4_idx + c_next])

    # Top flat quad (outward +Y) + corner fans + side bevel strips
    top_base = (n_rings - 1) * m
    faces.append([top_4_idx + 0, top_4_idx + 2, top_4_idx + 1])
    faces.append([top_4_idx + 0, top_4_idx + 3, top_4_idx + 2])
    for ci in range(4):
        c_next = (ci + 1) % 4
        arc_start = top_base + ci * cs
        for k in range(cs - 1):
            faces.append([top_4_idx + ci, arc_start + k + 1, arc_start + k])
        v_end = arc_start + cs - 1
        v_nxt = top_base + c_next * cs
        faces.append([top_4_idx + ci, v_nxt, v_end])
        faces.append([top_4_idx + ci, top_4_idx + c_next, v_nxt])

    return MeshData(np.vstack(verts_list), np.asarray(faces, dtype=np.int32), crease_angle=42.0, uv_mode="box").fix_winding()


def cylinder(
    radius: float = 0.5,
    height: float = 1.0,
    radius_top: float | None = None,
    segments: int = 32,
    bevel: float = 0.0,
    bevel_segs: int = 2,
    center: bool = True,
) -> MeshData:
    """Cylinder or tapered frustum along Y with optional beveled caps."""
    rb = float(radius)
    rt = rb if radius_top is None else float(radius_top)
    h = float(height)
    _positive("cylinder", height=h, **({"radius": rb} if rb != 0.0 or rt == 0.0 else {}), **({"radius_top": rt} if rt != 0.0 else {}))
    segs = max(int(segments), 6)
    ang = np.linspace(0.0, 2.0 * math.pi, segs, endpoint=False)
    unit = np.column_stack([np.cos(ang), np.sin(ang)])

    y0 = -h * 0.5 if center else 0.0
    y1 = h * 0.5 if center else h

    rings_xy: list[np.ndarray] = []
    ys: list[float] = []

    # Each end has its own rounding, so a narrow tip is never rounded by more than its own radius.
    bs = max(int(bevel_segs), 1) if bevel > 1e-7 else 0
    for r, y, up in ((rb, y0, 1.0), (rt, y1, -1.0)):
        if r <= 1e-3 * max(rb, rt):
            continue  # a point: the closing vertex alone makes the tip
        b = min(float(bevel), h * 0.45, r * 0.45) if bs else 0.0
        end = []
        for i in range(bs + 1):
            a = (math.pi * 0.5) * (i / bs) if bs else 0.0
            end.append((r - b * (1.0 - math.cos(a)), y + up * b * (1.0 - math.sin(a))))
        for radius_i, y_i in end[::-1] if up > 0 else end:
            rings_xy.append(unit * radius_i)
            ys.append(y_i)

    mesh = _cap_ring_grid(rings_xy, ys, close_bottom=True, close_top=True, crease_angle=40.0, uv_mode="cylindrical", tips=(y0, y1))
    mesh.sockets["bottom"] = make_socket("bottom", [0.0, y0, 0.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0])
    mesh.sockets["top"] = make_socket("top", [0.0, y1, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0])
    return mesh


def cone(radius: float = 0.5, height: float = 1.0, segments: int = 32, center: bool = True) -> MeshData:
    """True 1-apex watertight cone along +Y (zero degenerate micro-cap triangles!)."""
    r, h = float(radius), float(height)
    _positive("cone", radius=r, height=h)
    segs = max(int(segments), 6)
    y0 = -h * 0.5 if center else 0.0
    y1 = h * 0.5 if center else h
    ang = np.linspace(0.0, 2.0 * math.pi, segs, endpoint=False)
    ring = np.column_stack([np.cos(ang) * r, np.full(segs, y0), np.sin(ang) * r])
    verts = np.vstack([ring, [[0.0, y0, 0.0], [0.0, y1, 0.0]]])
    c_bot = segs
    apex = segs + 1
    faces = []
    for j in range(segs):
        jn = (j + 1) % segs
        faces.append([c_bot, j, jn])      # bottom cap (-Y)
        faces.append([apex, jn, j])       # side slope (outward)
    mesh = MeshData(verts, np.asarray(faces, dtype=np.int32), crease_angle=42.0, uv_mode="cylindrical").fix_winding()
    mesh.sockets["bottom"] = make_socket("bottom", [0.0, y0, 0.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0])
    mesh.sockets["top"] = make_socket("top", [0.0, y1, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0])
    return mesh


def sphere(radius: float = 0.5, subdivisions: int = 3) -> MeshData:
    """Smooth geodesic icosphere."""
    _positive("sphere", radius=float(radius))
    g = (1.0 + math.sqrt(5.0)) / 2.0
    v = np.array([[-1, g, 0], [1, g, 0], [-1, -g, 0], [1, -g, 0], [0, -1, g], [0, 1, g], [0, -1, -g], [0, 1, -g], [g, 0, -1], [g, 0, 1], [-g, 0, -1], [-g, 0, 1]], dtype=np.float64)
    f = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]])
    for _ in range(max(int(subdivisions), 1)):
        edges = np.sort(f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
        unique, index = np.unique(edges[:, 0] * len(v) + edges[:, 1], return_inverse=True)
        mid = (index.reshape(-1, 3) + len(v)).T
        v = np.vstack([v, v[unique // len(v)] + v[unique % len(v)]])
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        a, b, c = f.T
        f = np.vstack([np.stack(t, axis=1) for t in ((a, mid[0], mid[2]), (b, mid[1], mid[0]), (c, mid[2], mid[1]), tuple(mid))])
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return MeshData(v * float(radius), f, crease_angle=85.0)


def capsule(radius: float = 0.25, height: float = 1.0, segments: int = 28, rings: int = 8, center: bool = True) -> MeshData:
    """Smooth capsule along Y where `height` is the TOTAL height including hemispherical ends."""
    r = float(radius)
    _positive("capsule", radius=r, height=float(height))
    total_h = max(float(height), 2.0 * r + 1e-5)
    cyl_h = total_h - 2.0 * r
    y_bot = -total_h * 0.5 if center else 0.0
    y_top = total_h * 0.5 if center else total_h
    cy_bot = y_bot + r
    cy_top = y_top - r

    segs = max(int(segments), 8)
    ang = np.linspace(0.0, 2.0 * math.pi, segs, endpoint=False)
    unit = np.column_stack([np.cos(ang), np.sin(ang)])

    rings_xy: list[np.ndarray] = []
    ys: list[float] = []
    nr = max(int(rings), 3)
    # Bottom hemisphere
    for i in range(1, nr + 1):
        phi = -math.pi * 0.5 + (math.pi * 0.5) * (i / nr)
        rings_xy.append(unit * (r * math.cos(phi)))
        ys.append(cy_bot + r * math.sin(phi))
    # Top hemisphere
    for i in range(0, nr):
        phi = (math.pi * 0.5) * (i / nr)
        if i == 0 and cyl_h < 1e-6:
            continue
        rings_xy.append(unit * (r * math.cos(phi)))
        ys.append(cy_top + r * math.sin(phi))

    mesh = _cap_ring_grid(rings_xy, ys, close_bottom=False, close_top=False, crease_angle=85.0, uv_mode="cylindrical")
    # Close poles cleanly
    verts = mesh.vertices
    faces = list(mesh.faces)
    m = segs
    bot_pole = len(verts)
    top_pole = bot_pole + 1
    verts = np.vstack([verts, [[0.0, y_bot, 0.0], [0.0, y_top, 0.0]]])
    top_base = (len(rings_xy) - 1) * m
    for j in range(m):
        jn = (j + 1) % m
        faces.append([bot_pole, j, jn])
        faces.append([top_pole, top_base + jn, top_base + j])
    out = MeshData(verts, np.asarray(faces, dtype=np.int32), crease_angle=85.0, uv_mode="cylindrical").fix_winding()
    out.sockets["bottom"] = make_socket("bottom", [0.0, y_bot, 0.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0])
    out.sockets["top"] = make_socket("top", [0.0, y_top, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0])
    return out


def torus(
    major_radius: float = 0.5,
    minor_radius: float = 0.12,
    major_segs: int = 48,
    minor_segs: int = 24,
    plane: str = "xz",
) -> MeshData:
    """Smooth torus lying in the given plane (`xz`, `xy`, or `yz`)."""
    R, r = float(major_radius), float(minor_radius)
    _positive("torus", major_radius=R, minor_radius=r)
    nu, nv = max(int(major_segs), 12), max(int(minor_segs), 8)
    u = np.linspace(0.0, 2.0 * math.pi, nu, endpoint=False)
    v = np.linspace(0.0, 2.0 * math.pi, nv, endpoint=False)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    c_u, s_u = np.cos(uu), np.sin(uu)
    c_v, s_v = np.cos(vv), np.sin(vv)
    rad = R + r * c_v
    if plane == "xz":
        x, y, z = rad * c_u, r * s_v, rad * s_u
    elif plane == "xy":
        x, y, z = rad * c_u, rad * s_u, r * s_v
    elif plane == "yz":
        x, y, z = r * s_v, rad * c_u, rad * s_u
    else:
        raise ValueError(f"plane must be xz, xy, or yz, got '{plane}'")

    verts = np.column_stack([x.ravel(), y.ravel(), z.ravel()])
    faces = []
    for i in range(nu):
        inext = (i + 1) % nu
        for j in range(nv):
            jnext = (j + 1) % nv
            a = i * nv + j
            b = inext * nv + j
            c = inext * nv + jnext
            d = i * nv + jnext
            faces.append([a, b, c])
            faces.append([a, c, d])
    return MeshData(verts, np.asarray(faces, dtype=np.int32), crease_angle=85.0, uv_mode="box").fix_winding()


def tube(
    outer_radius: float,
    inner_radius: float,
    height: float,
    segments: int = 32,
    bevel: float = 0.0,
    center: bool = True,
) -> MeshData:
    """Hollow cylindrical tube/collar/ring along Y."""
    from .generators import extrude

    _positive("tube", outer_radius=outer_radius, inner_radius=inner_radius, height=height)
    if inner_radius >= outer_radius:
        raise ValueError(f"tube: inner_radius ({inner_radius}) must be smaller than outer_radius ({outer_radius}).")
    prof = Profile2D.ring(outer_radius, inner_radius, segments=segments)
    return extrude(prof, height=height, bevel=bevel, center_y=center).with_uv("cylindrical")


def prism(sides: int = 6, radius: float = 0.5, height: float = 1.0, bevel: float = 0.0, center: bool = True) -> MeshData:
    """Regular N-sided prism along Y."""
    from .generators import extrude

    _positive("prism", radius=radius, height=height)
    prof = Profile2D.ngon(sides, radius)
    return extrude(prof, height=height, bevel=bevel, center_y=center)


def wedge(
    width: float = 1.0,
    height: float = 0.5,
    depth: float = 1.0,
    top_width: float = 0.02,
    center: bool = True,
) -> MeshData:
    """Tapered symmetric wedge along Y (bottom width -> top_width ridge)."""
    _positive("wedge", width=width, height=height, depth=depth)
    hw0 = width * 0.5
    hw1 = max(top_width * 0.5, 1e-4)
    hd = depth * 0.5
    y0 = -height * 0.5 if center else 0.0
    y1 = height * 0.5 if center else height
    verts = np.array(
        [
            [-hw0, y0, -hd],
            [hw0, y0, -hd],
            [hw0, y0, hd],
            [-hw0, y0, hd],
            [-hw1, y1, -hd],
            [hw1, y1, -hd],
            [hw1, y1, hd],
            [-hw1, y1, hd],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 1, 2],
            [0, 2, 3],  # bottom
            [4, 6, 5],
            [4, 7, 6],  # top
            [0, 4, 5],
            [0, 5, 1],  # back
            [2, 6, 7],
            [2, 7, 3],  # front
            [1, 5, 6],
            [1, 6, 2],  # right
            [3, 7, 4],
            [3, 4, 0],  # left
        ],
        dtype=np.int32,
    )
    return MeshData(verts, faces, crease_angle=35.0, uv_mode="box").fix_winding()


def plane(
    width: float = 10.0,
    depth: float = 10.0,
    segs_x: int = 1,
    segs_z: int = 1,
    y: float = 0.0,
    thickness: float = 0.0,
) -> MeshData:
    """Horizontal plane in XZ at height `y` (v=1 at -Z North/top, v=0 at +Z South/bottom -> 100% GLB & preview upright!).

    Set `thickness > 0` for a 100% watertight solid slab (0 open edges!).
    """
    _positive("plane", width=width, depth=depth)
    if thickness > 1e-7:
        t = float(thickness)
        hw, hd = float(width) * 0.5, float(depth) * 0.5
        m_box = box(width, t, depth, bevel=0.0, center=True).translate(0.0, float(y) - t * 0.5, 0.0)
        u = (m_box.vertices[:, 0] + hw) / max(float(width), 1e-6)
        v = (hd - m_box.vertices[:, 2]) / max(float(depth), 1e-6)
        m_box.uvs = np.column_stack([u, v]).astype(np.float32)
        m_box.uv_mode = "preserve"
        return m_box

    nx = max(int(segs_x), 1)
    nz = max(int(segs_z), 1)
    xs = np.linspace(-width * 0.5, width * 0.5, nx + 1)
    zs = np.linspace(-depth * 0.5, depth * 0.5, nz + 1)
    xx, zz = np.meshgrid(xs, zs, indexing="xy")
    yy = np.full_like(xx, float(y))
    verts = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])
    u = (xx.ravel() + width * 0.5) / max(width, 1e-6)
    v = (depth * 0.5 - zz.ravel()) / max(depth, 1e-6)
    uvs = np.column_stack([u, v]).astype(np.float32)

    cols = nx + 1
    r = np.arange(nz)[:, None]
    c = np.arange(nx)[None, :]
    i0 = r * cols + c
    i1 = i0 + 1
    i2 = i0 + cols
    i3 = i2 + 1
    t1 = np.stack([i0, i2, i1], axis=-1).reshape(-1, 3)
    t2 = np.stack([i1, i2, i3], axis=-1).reshape(-1, 3)
    faces = np.vstack([t1, t2]).astype(np.int32)
    return MeshData(verts, faces, uvs=uvs, crease_angle=85.0, uv_mode="preserve")


def decal_plate(
    width: float,
    height: float,
    thickness: float = 0.0015,
    facing: str = "+z",
) -> MeshData:
    """100% watertight thin plate with guaranteed upright, non-mirrored [0..1] UVs in BOTH preview & GLB!

    Use instead of 0-thickness `plane()` for laptop screens, back-lid logos (e.g. `facing='-z'`), stickers, scoreboards, and signs!
    `facing`: `"+z"` (front), `"-z"` (back, e.g. laptop lid logo!), `"+y"` (top, e.g. trackpad/keyboard deck), `"+x"`, `"-x"`.
    """
    w, h, t = float(width), float(height), max(float(thickness), 1e-4)
    _positive("decal_plate", width=w, height=h)
    f = facing.strip().lower()
    if f in ("+z", "z", "front"):
        m = box(w, h, t, bevel=0.0, center=True)
        u = (m.vertices[:, 0] + w * 0.5) / max(w, 1e-6)
        v = (m.vertices[:, 1] + h * 0.5) / max(h, 1e-6)
    elif f in ("-z", "back"):
        # Looking at -Z face from behind: left-to-right is -X -> +X reversed!
        m = box(w, h, t, bevel=0.0, center=True)
        u = (w * 0.5 - m.vertices[:, 0]) / max(w, 1e-6)
        v = (m.vertices[:, 1] + h * 0.5) / max(h, 1e-6)
    elif f in ("+y", "y", "top"):
        # Looking down from +Y: left-to-right is +X, top-to-bottom is -Z -> +Z
        m = box(w, t, h, bevel=0.0, center=True)
        u = (m.vertices[:, 0] + w * 0.5) / max(w, 1e-6)
        v = (h * 0.5 - m.vertices[:, 2]) / max(h, 1e-6)
    elif f in ("-y", "bottom"):
        # Looking up from -Y (up = -Z): left-to-right is +X -> -X, top-to-bottom is -Z -> +Z
        m = box(w, t, h, bevel=0.0, center=True)
        u = (w * 0.5 - m.vertices[:, 0]) / max(w, 1e-6)
        v = (h * 0.5 - m.vertices[:, 2]) / max(h, 1e-6)
    elif f in ("+x", "x", "right"):
        m = box(t, h, w, bevel=0.0, center=True)
        u = (w * 0.5 - m.vertices[:, 2]) / max(w, 1e-6)
        v = (m.vertices[:, 1] + h * 0.5) / max(h, 1e-6)
    elif f in ("-x", "left"):
        m = box(t, h, w, bevel=0.0, center=True)
        u = (m.vertices[:, 2] + w * 0.5) / max(w, 1e-6)
        v = (m.vertices[:, 1] + h * 0.5) / max(h, 1e-6)
    else:
        raise ValueError(f"Unknown facing '{facing}'. Use +z, -z, +y, +x, or -x.")
    m.uvs = np.column_stack([u, v]).astype(np.float32)
    m.uv_mode = "preserve"
    return m
