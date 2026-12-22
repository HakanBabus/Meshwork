"""Built-in GPU denoiser for path-traced images: variance-guided a-trous filtering, no external binaries."""

from __future__ import annotations

from importlib import resources
from typing import Any

import numpy as np

_PASSES = 5


class Denoiser:
    """Filters accumulated light while keeping textures, geometry edges, and sharp reflections.

    Light is divided by albedo first, so texture detail is never blurred, and the filter width follows the
    variance measured in each pixel, so converged areas are left alone.
    """

    def __init__(self, ctx: Any) -> None:
        self.ctx = ctx
        src = resources.files("meshwork.render").joinpath("shaders/denoise.glsl").read_text(encoding="utf-8")
        self.program = ctx.compute_shader(src)
        for unit, name in enumerate(("u_src", "u_albedo", "u_normal")):
            self.program[name].value = unit

    def run(self, color: Any, albedo: Any, normal: Any, samples: int) -> np.ndarray:
        """Take the summed render targets and return the filtered `(H, W, 3)` linear image."""
        w, h = color.size
        ping = [self.ctx.texture((w, h), 4, dtype="f4") for _ in range(2)]
        try:
            albedo.use(1)
            normal.use(2)
            self.program["u_samples"].value = float(samples)
            src = color
            for i, stage in enumerate([0, *range(1, _PASSES + 1), -1]):
                dst = ping[i % 2]
                src.use(0)
                dst.bind_to_image(3, read=False, write=True)
                self.program["u_pass"].value = stage
                self.program["u_step"].value = 1 << max(stage - 1, 0)
                self.program["u_offset"].value = (0, 0)
                self.program.run((w + 7) // 8, (h + 7) // 8, 1)
                self.ctx.memory_barrier()
                src = dst
            return np.frombuffer(src.read(), dtype=np.float32).reshape(h, w, 4)[..., :3]
        finally:
            for tex in ping:
                tex.release()
