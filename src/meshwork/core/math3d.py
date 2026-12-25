"""3D math utilities: transforms, frames, quaternions, and parallel-transport frames."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

Vec3Like = Sequence[float] | np.ndarray


def as_vec3(v: Vec3Like) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64).reshape(3)
    return arr


def normalize(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norm = float(np.linalg.norm(v))
    if norm < eps:
        return np.zeros_like(v, dtype=np.float64)
    return v / norm


def normalize_rows(arr: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    safe = np.where(norms < eps, 1.0, norms)
    out = arr / safe
    out = np.where(norms < eps, 0.0, out)
    return out


def orthonormal_basis(normal: Vec3Like, tangent_hint: Vec3Like | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return right-handed orthonormal basis (tangent, bitangent, normal) with z-axis = normal."""
    n = normalize(as_vec3(normal))
    if np.linalg.norm(n) < 1e-9:
        n = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    if tangent_hint is not None:
        t = as_vec3(tangent_hint)
        t = t - np.dot(t, n) * n
        if np.linalg.norm(t) > 1e-7:
            t = normalize(t)
            b = normalize(np.cross(n, t))
            return t, b, n
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(n, ref))) > 0.92:
        ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    t = normalize(np.cross(ref, n))
    b = normalize(np.cross(n, t))
    return t, b, n


def mat4_identity() -> np.ndarray:
    return np.eye(4, dtype=np.float64)


def mat4_translate(x: float, y: float, z: float) -> np.ndarray:
    m = np.eye(4, dtype=np.float64)
    m[:3, 3] = [float(x), float(y), float(z)]
    return m


def mat4_scale(sx: float, sy: float | None = None, sz: float | None = None) -> np.ndarray:
    if sy is None:
        sy = sx
    if sz is None:
        sz = sx
    m = np.eye(4, dtype=np.float64)
    m[0, 0] = float(sx)
    m[1, 1] = float(sy)
    m[2, 2] = float(sz)
    return m


def mat4_rotate_x(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    m = np.eye(4, dtype=np.float64)
    m[1, 1], m[1, 2] = c, -s
    m[2, 1], m[2, 2] = s, c
    return m


def mat4_rotate_y(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    m = np.eye(4, dtype=np.float64)
    m[0, 0], m[0, 2] = c, s
    m[2, 0], m[2, 2] = -s, c
    return m


def mat4_rotate_z(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    m = np.eye(4, dtype=np.float64)
    m[0, 0], m[0, 1] = c, -s
    m[1, 0], m[1, 1] = s, c
    return m


def mat4_rotate_euler(rx: float = 0.0, ry: float = 0.0, rz: float = 0.0) -> np.ndarray:
    """Intrinsic Z-Y-X / extrinsic X-Y-Z rotation matrix from degrees."""
    return mat4_rotate_z(rz) @ mat4_rotate_y(ry) @ mat4_rotate_x(rx)


def mat4_trs(
    pos: Vec3Like = (0.0, 0.0, 0.0),
    rot: Vec3Like = (0.0, 0.0, 0.0),
    scale: float | Vec3Like = 1.0,
) -> np.ndarray:
    """Compose a 4x4 Translation * Rotation(Euler deg) * Scale matrix (ideal for `scene.add_instances`)."""
    px, py, pz = as_vec3(pos)
    rx, ry, rz = as_vec3(rot)
    if isinstance(scale, (int, float, np.floating, np.integer)):
        sx = sy = sz = float(scale)
    else:
        sx, sy, sz = as_vec3(scale)
    return mat4_translate(px, py, pz) @ mat4_rotate_euler(rx, ry, rz) @ mat4_scale(sx, sy, sz)


def quat_about(axis: Vec3Like, deg: float) -> np.ndarray:
    """Quaternion (x, y, z, w) for a turn about an axis."""
    half = math.radians(deg) * 0.5
    return np.array([*(normalize(as_vec3(axis)) * math.sin(half)), math.cos(half)])


def quat_multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The turn `b` followed by the turn `a`."""
    return np.array([*(a[3] * b[:3] + b[3] * a[:3] + np.cross(a[:3], b[:3])), a[3] * b[3] - a[:3] @ b[:3]])


def mat4_from_quat(q: np.ndarray) -> np.ndarray:
    sine = float(np.linalg.norm(q[:3]))
    return mat4_rotate_axis_angle(q[:3], math.degrees(2.0 * math.atan2(sine, q[3]))) if sine > 1e-12 else mat4_identity()


def mat4_rotate_axis_angle(axis: Vec3Like, deg: float) -> np.ndarray:
    a = normalize(as_vec3(axis))
    if np.linalg.norm(a) < 1e-9 or abs(deg) < 1e-12:
        return mat4_identity()
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    t = 1.0 - c
    x, y, z = a
    m = np.eye(4, dtype=np.float64)
    m[:3, :3] = np.array(
        [
            [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
            [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
            [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
        ],
        dtype=np.float64,
    )
    return m


def mat4_rotation_between(v_from: Vec3Like, v_to: Vec3Like) -> np.ndarray:
    """Shortest-arc 4x4 rotation matrix taking unit vector v_from to v_to."""
    a = normalize(as_vec3(v_from))
    b = normalize(as_vec3(v_to))
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if dot > 1.0 - 1e-9:
        return mat4_identity()
    if dot < -1.0 + 1e-9:
        ortho, _, _ = orthonormal_basis(a)
        return mat4_rotate_axis_angle(ortho, 180.0)
    axis = normalize(np.cross(a, b))
    angle_deg = math.degrees(math.acos(dot))
    return mat4_rotate_axis_angle(axis, angle_deg)


def mat4_from_frame(origin: Vec3Like, x_axis: Vec3Like, y_axis: Vec3Like, z_axis: Vec3Like) -> np.ndarray:
    m = np.eye(4, dtype=np.float64)
    m[:3, 0] = normalize(as_vec3(x_axis))
    m[:3, 1] = normalize(as_vec3(y_axis))
    m[:3, 2] = normalize(as_vec3(z_axis))
    m[:3, 3] = as_vec3(origin)
    return m


def mat4_look_at(eye: Vec3Like, target: Vec3Like, up: Vec3Like = (0.0, 1.0, 0.0)) -> np.ndarray:
    """Right-handed OpenGL view matrix (world -> camera space)."""
    e = as_vec3(eye)
    t = as_vec3(target)
    u = as_vec3(up)
    f = normalize(t - e)
    if np.linalg.norm(f) < 1e-9:
        f = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    if abs(float(np.dot(f, normalize(u)))) > 0.999:
        u = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        if abs(float(np.dot(f, u))) > 0.999:
            u = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    s = normalize(np.cross(f, u))
    u_true = np.cross(s, f)
    m = np.eye(4, dtype=np.float64)
    m[0, :3] = s
    m[1, :3] = u_true
    m[2, :3] = -f
    m[0, 3] = -float(np.dot(s, e))
    m[1, 3] = -float(np.dot(u_true, e))
    m[2, 3] = float(np.dot(f, e))
    return m


def mat4_perspective(fov_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
    f = 1.0 / math.tan(math.radians(fov_deg) * 0.5)
    m = np.zeros((4, 4), dtype=np.float64)
    m[0, 0] = f / max(aspect, 1e-6)
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2.0 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m


def mat4_ortho(left: float, right: float, bottom: float, top: float, near: float, far: float) -> np.ndarray:
    m = np.eye(4, dtype=np.float64)
    m[0, 0] = 2.0 / max(right - left, 1e-9)
    m[1, 1] = 2.0 / max(top - bottom, 1e-9)
    m[2, 2] = -2.0 / max(far - near, 1e-9)
    m[0, 3] = -(right + left) / max(right - left, 1e-9)
    m[1, 3] = -(top + bottom) / max(top - bottom, 1e-9)
    m[2, 3] = -(far + near) / max(far - near, 1e-9)
    return m


def transform_points(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64)
    if pts.size == 0:
        return pts.reshape(0, 3)
    rot = matrix[:3, :3]
    trans = matrix[:3, 3]
    return pts @ rot.T + trans


def transform_vectors(vectors: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    vecs = np.asarray(vectors, dtype=np.float64)
    if vecs.size == 0:
        return vecs.reshape(0, 3)
    return vecs @ matrix[:3, :3].T


def parallel_transport_frames(
    points: np.ndarray,
    closed: bool = False,
    initial_normal: Vec3Like | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Rotation-Minimizing Frames (tangent, normal, binormal) using double reflection.

    Avoids Frenet flips at inflection points and straight segments.
    For closed loops, distributes residual twist smoothly around the loop so start and end match.
    """
    pts = np.asarray(points, dtype=np.float64)
    n = len(pts)
    if n < 2:
        t = np.array([[0.0, 1.0, 0.0]], dtype=np.float64)
        u = np.array([[1.0, 0.0, 0.0]], dtype=np.float64)
        b = np.array([[0.0, 0.0, 1.0]], dtype=np.float64)
        return t, u, b

    tangents = np.zeros((n, 3), dtype=np.float64)
    if closed:
        for i in range(n):
            tangents[i] = normalize(pts[(i + 1) % n] - pts[(i - 1) % n])
    else:
        tangents[0] = normalize(pts[1] - pts[0])
        tangents[-1] = normalize(pts[-1] - pts[-2])
        if n > 2:
            tangents[1:-1] = normalize_rows(pts[2:] - pts[:-2])

    # Fallback for any degenerate zero tangent
    for i in range(n):
        if np.linalg.norm(tangents[i]) < 1e-9:
            tangents[i] = tangents[i - 1] if i > 0 else np.array([0.0, 1.0, 0.0])

    normals = np.zeros((n, 3), dtype=np.float64)
    binormals = np.zeros((n, 3), dtype=np.float64)

    # Initial reference normal orthogonal to tangents[0]
    u0, b0, _ = orthonormal_basis(tangents[0], tangent_hint=initial_normal)
    normals[0] = u0
    binormals[0] = b0

    # Double reflection method (Wang et al. 2008)
    for i in range(n - 1):
        v1 = pts[i + 1] - pts[i]
        c1 = float(np.dot(v1, v1))
        if c1 < 1e-16:
            normals[i + 1] = normals[i]
            binormals[i + 1] = binormals[i]
            continue
        r_l = normals[i] - (2.0 / c1) * float(np.dot(v1, normals[i])) * v1
        t_l = tangents[i] - (2.0 / c1) * float(np.dot(v1, tangents[i])) * v1
        v2 = tangents[i + 1] - t_l
        c2 = float(np.dot(v2, v2))
        if c2 < 1e-16:
            u_next = r_l
        else:
            u_next = r_l - (2.0 / c2) * float(np.dot(v2, r_l)) * v2
        u_next = u_next - float(np.dot(u_next, tangents[i + 1])) * tangents[i + 1]
        u_next = normalize(u_next)
        if np.linalg.norm(u_next) < 1e-9:
            u_next, _, _ = orthonormal_basis(tangents[i + 1])
        normals[i + 1] = u_next
        binormals[i + 1] = normalize(np.cross(tangents[i + 1], u_next))

    if closed and n > 2:
        # Transport one final step from n-1 back to 0 and distribute twist correction evenly
        v1 = pts[0] - pts[-1]
        c1 = float(np.dot(v1, v1))
        if c1 > 1e-16:
            r_l = normals[-1] - (2.0 / c1) * float(np.dot(v1, normals[-1])) * v1
            t_l = tangents[-1] - (2.0 / c1) * float(np.dot(v1, tangents[-1])) * v1
            v2 = tangents[0] - t_l
            c2 = float(np.dot(v2, v2))
            u_end = r_l if c2 < 1e-16 else r_l - (2.0 / c2) * float(np.dot(v2, r_l)) * v2
            u_end = normalize(u_end - float(np.dot(u_end, tangents[0])) * tangents[0])
            cos_a = float(np.clip(np.dot(u_end, normals[0]), -1.0, 1.0))
            sin_a = float(np.dot(np.cross(u_end, normals[0]), tangents[0]))
            twist = math.atan2(sin_a, cos_a)
            if abs(twist) > 1e-7:
                for i in range(n):
                    ang = twist * (i / n)
                    ca, sa = math.cos(ang), math.sin(ang)
                    n_rot = normals[i] * ca + binormals[i] * sa
                    normals[i] = normalize(n_rot)
                    binormals[i] = normalize(np.cross(tangents[i], normals[i]))

    return tangents, normals, binormals
