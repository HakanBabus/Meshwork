"""Fast, deterministic, vectorized 2D/3D procedural noise (Perlin, fBm, Ridged, Worley)."""

from __future__ import annotations

import numpy as np


def _perm_table(seed: int) -> np.ndarray:
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    p = rng.permutation(256).astype(np.int32)
    return np.concatenate([p, p])


def _fade(t: np.ndarray) -> np.ndarray:
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def _lerp(a: np.ndarray, b: np.ndarray, t: np.ndarray) -> np.ndarray:
    return a + t * (b - a)


# 8 unit 2D gradients
_GRAD2 = np.array(
    [
        [1.0, 0.0],
        [-1.0, 0.0],
        [0.0, 1.0],
        [0.0, -1.0],
        [0.70710678, 0.70710678],
        [-0.70710678, 0.70710678],
        [0.70710678, -0.70710678],
        [-0.70710678, -0.70710678],
    ],
    dtype=np.float64,
)

# 12 standard Perlin 3D gradients
_GRAD3 = np.array(
    [
        [1, 1, 0],
        [-1, 1, 0],
        [1, -1, 0],
        [-1, -1, 0],
        [1, 0, 1],
        [-1, 0, 1],
        [1, 0, -1],
        [-1, 0, -1],
        [0, 1, 1],
        [0, -1, 1],
        [0, 1, -1],
        [0, -1, -1],
    ],
    dtype=np.float64,
) / np.sqrt(2.0)


def _perlin2d_grid(x: np.ndarray, y: np.ndarray, p: np.ndarray, period: int | None) -> np.ndarray:
    """Perlin noise on a regular grid: interpolate each lattice row along x once, then blend rows along y."""
    xi, yi = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    xf, yf = x - xi, (y - yi)[:, None]
    y0 = int(yi.min())
    rows = np.arange(y0, int(yi.max()) + 2)

    def wrap(i: np.ndarray) -> np.ndarray:
        return (np.mod(i, int(period)) if period else i) & 255

    def gradients(cols: np.ndarray) -> np.ndarray:
        return _GRAD2[p[p[wrap(cols)][None, :] + wrap(rows)[:, None]] & 7]

    a, b, u = gradients(xi), gradients(xi + 1), _fade(xf)
    along_x = _lerp(a[..., 0] * xf, b[..., 0] * (xf - 1.0), u)
    along_y = _lerp(a[..., 1], b[..., 1], u)
    r = yi - y0
    low = along_x[r] + along_y[r] * yf
    high = along_x[r + 1] + along_y[r + 1] * (yf - 1.0)
    return _lerp(low, high, _fade(yf)) * 1.41421356


def perlin2d(x: np.ndarray, y: np.ndarray, seed: int = 0, period: int | None = None) -> np.ndarray:
    """Vectorized 2D Perlin gradient noise (optionally exact-periodic!) returning values roughly in [-1, 1]."""
    p = _perm_table(seed)
    if np.ndim(x) == 2 and x.shape == np.shape(y) and x.size and np.all(x == x[:1]) and np.all(y == y[:, :1]):
        # Lattice rows are only worth it when the grid is finer than the noise.
        if np.ptp(y[:, 0]) < 2 * len(y):
            return _perlin2d_grid(x[0], y[:, 0], p, period)
    xi = np.floor(x).astype(np.int32)
    yi = np.floor(y).astype(np.int32)
    xf = x - xi
    yf = y - yi

    if period is not None and period > 0:
        per = int(period)
        x0 = np.mod(xi, per) & 255
        y0 = np.mod(yi, per) & 255
        x1 = np.mod(xi + 1, per) & 255
        y1 = np.mod(yi + 1, per) & 255
    else:
        x0 = xi & 255
        y0 = yi & 255
        x1 = (x0 + 1) & 255
        y1 = (y0 + 1) & 255

    u = _fade(xf)
    v = _fade(yf)

    aa = p[p[x0] + y0] & 7
    ab = p[p[x0] + y1] & 7
    ba = p[p[x1] + y0] & 7
    bb = p[p[x1] + y1] & 7

    g_aa = _GRAD2[aa]
    g_ab = _GRAD2[ab]
    g_ba = _GRAD2[ba]
    g_bb = _GRAD2[bb]

    n00 = g_aa[..., 0] * xf + g_aa[..., 1] * yf
    n10 = g_ba[..., 0] * (xf - 1.0) + g_ba[..., 1] * yf
    n01 = g_ab[..., 0] * xf + g_ab[..., 1] * (yf - 1.0)
    n11 = g_bb[..., 0] * (xf - 1.0) + g_bb[..., 1] * (yf - 1.0)

    nx0 = _lerp(n00, n10, u)
    nx1 = _lerp(n01, n11, u)
    return _lerp(nx0, nx1, v) * 1.41421356


def perlin3d(x: np.ndarray, y: np.ndarray, z: np.ndarray, seed: int = 0) -> np.ndarray:
    """Vectorized 3D Perlin gradient noise returning values roughly in [-1, 1]."""
    p = _perm_table(seed)
    xi = np.floor(x).astype(np.int32)
    yi = np.floor(y).astype(np.int32)
    zi = np.floor(z).astype(np.int32)
    xf = x - xi
    yf = y - yi
    zf = z - zi
    xi &= 255
    yi &= 255
    zi &= 255

    u = _fade(xf)
    v = _fade(yf)
    w = _fade(zf)

    aaa = p[p[p[xi] + yi] + zi] % 12
    aba = p[p[p[xi] + yi + 1] + zi] % 12
    aab = p[p[p[xi] + yi] + zi + 1] % 12
    abb = p[p[p[xi] + yi + 1] + zi + 1] % 12
    baa = p[p[p[xi + 1] + yi] + zi] % 12
    bba = p[p[p[xi + 1] + yi + 1] + zi] % 12
    bab = p[p[p[xi + 1] + yi] + zi + 1] % 12
    bbb = p[p[p[xi + 1] + yi + 1] + zi + 1] % 12

    def dot_g(idx: np.ndarray, dx: np.ndarray, dy: np.ndarray, dz: np.ndarray) -> np.ndarray:
        g = _GRAD3[idx]
        return g[..., 0] * dx + g[..., 1] * dy + g[..., 2] * dz

    x1 = _lerp(dot_g(aaa, xf, yf, zf), dot_g(baa, xf - 1.0, yf, zf), u)
    x2 = _lerp(dot_g(aba, xf, yf - 1.0, zf), dot_g(bba, xf - 1.0, yf - 1.0, zf), u)
    y1 = _lerp(x1, x2, v)

    x3 = _lerp(dot_g(aab, xf, yf, zf - 1.0), dot_g(bab, xf - 1.0, yf, zf - 1.0), u)
    x4 = _lerp(dot_g(abb, xf, yf - 1.0, zf - 1.0), dot_g(bbb, xf - 1.0, yf - 1.0, zf - 1.0), u)
    y2 = _lerp(x3, x4, v)

    return _lerp(y1, y2, w) * 1.15


def fbm2d(
    x: np.ndarray,
    y: np.ndarray,
    octaves: int = 5,
    lacunarity: float = 2.0,
    gain: float = 0.5,
    seed: int = 0,
) -> np.ndarray:
    """Multi-octave 2D fractional Brownian motion in roughly [-1, 1]."""
    total = np.zeros_like(x, dtype=np.float64)
    amp = 1.0
    freq = 1.0
    norm = 0.0
    for i in range(octaves):
        total += amp * perlin2d(x * freq, y * freq, seed=seed + i * 1013)
        norm += amp
        amp *= gain
        freq *= lacunarity
    return total / max(norm, 1e-9)


def ridged2d(
    x: np.ndarray,
    y: np.ndarray,
    octaves: int = 5,
    lacunarity: float = 2.1,
    gain: float = 0.5,
    seed: int = 0,
) -> np.ndarray:
    """Sharp mountain-ridge multifractal noise in [0, 1]."""
    total = np.zeros_like(x, dtype=np.float64)
    amp = 1.0
    freq = 1.0
    norm = 0.0
    weight = np.ones_like(x, dtype=np.float64)
    for i in range(octaves):
        n = 1.0 - np.abs(perlin2d(x * freq, y * freq, seed=seed + i * 2027))
        n = np.clip(n, 0.0, 1.0) ** 2
        n *= weight
        weight = np.clip(n * 1.8, 0.2, 1.0)
        total += n * amp
        norm += amp
        amp *= gain
        freq *= lacunarity
    return total / max(norm, 1e-9)


def fbm3d(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    octaves: int = 4,
    lacunarity: float = 2.0,
    gain: float = 0.5,
    seed: int = 0,
) -> np.ndarray:
    """Multi-octave 3D fractional Brownian motion in roughly [-1, 1]."""
    total = np.zeros_like(x, dtype=np.float64)
    amp = 1.0
    freq = 1.0
    norm = 0.0
    for i in range(octaves):
        total += amp * perlin3d(x * freq, y * freq, z * freq, seed=seed + i * 1619)
        norm += amp
        amp *= gain
        freq *= lacunarity
    return total / max(norm, 1e-9)


def worley2d(x: np.ndarray, y: np.ndarray, seed: int = 0, period: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized 2D Worley/Voronoi cellular noise (optionally seamless-periodic!) returning (F1, F2 - F1)."""
    ix = np.floor(x).astype(np.int32)
    iy = np.floor(y).astype(np.int32)
    fx = x - ix
    fy = y - iy

    f1 = np.full_like(x, 1e9, dtype=np.float64)
    f2 = np.full_like(x, 1e9, dtype=np.float64)
    s_u = np.uint64(int(seed) & 0xFFFFFFFF)
    mask = np.uint64(0xFFFFFFFF)

    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            cxi = ix + dx
            cyi = iy + dy
            if period is not None and period > 0:
                cxi = np.mod(cxi, int(period))
                cyi = np.mod(cyi, int(period))
            cx = cxi.astype(np.uint64)
            cy = cyi.astype(np.uint64)
            h1 = (cx * np.uint64(374761393) + cy * np.uint64(668265263) + s_u * np.uint64(1442695041)) & mask
            h1 = ((h1 ^ (h1 >> np.uint64(13))) * np.uint64(1274126177)) & mask
            h2 = (cx * np.uint64(668265263) + cy * np.uint64(2147483647) + (s_u + np.uint64(7919)) * np.uint64(374761393)) & mask
            h2 = ((h2 ^ (h2 >> np.uint64(13))) * np.uint64(1274126177)) & mask
            px = dx + (h1.astype(np.float64) / 4294967296.0) * 0.85 + 0.075
            py = dy + (h2.astype(np.float64) / 4294967296.0) * 0.85 + 0.075
            dist = np.hypot(px - fx, py - fy)
            closer = dist < f1
            f2 = np.where(closer, f1, np.minimum(f2, dist))
            f1 = np.where(closer, dist, f1)

    return f1, np.clip(f2 - f1, 0.0, 2.0)


def worley3d(x: np.ndarray, y: np.ndarray, z: np.ndarray, seed: int = 0) -> np.ndarray:
    """Vectorized 3D Worley distance F1 (great for hammered metal dimples & rock cells)."""
    ix = np.floor(x).astype(np.int32)
    iy = np.floor(y).astype(np.int32)
    iz = np.floor(z).astype(np.int32)
    fx = x - ix
    fy = y - iy
    fz = z - iz

    f1 = np.full_like(x, 1e9, dtype=np.float64)
    s_u = np.uint64(int(seed) & 0xFFFFFFFF)
    mask = np.uint64(0xFFFFFFFF)
    for dz in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                cx = (ix + dx).astype(np.uint64)
                cy = (iy + dy).astype(np.uint64)
                cz = (iz + dz).astype(np.uint64)
                h = (
                    (cx * np.uint64(73856093))
                    ^ (cy * np.uint64(19349663))
                    ^ (cz * np.uint64(83492791))
                    ^ (s_u * np.uint64(2654435761))
                ) & mask
                h1 = (h * np.uint64(1664525) + np.uint64(1013904223)) & mask
                h2 = (h1 * np.uint64(22695477) + np.uint64(1)) & mask
                h3 = (h2 * np.uint64(1103515245) + np.uint64(12345)) & mask
                hx = h1.astype(np.float64) / 4294967296.0
                hy = h2.astype(np.float64) / 4294967296.0
                hz = h3.astype(np.float64) / 4294967296.0
                d = np.sqrt((dx + hx - fx) ** 2 + (dy + hy - fy) ** 2 + (dz + hz - fz) ** 2)
                f1 = np.minimum(f1, d)
    return f1
