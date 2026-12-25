"""Shared headless OpenGL context for the rasterizer and the path tracer."""

from __future__ import annotations

import sys

import moderngl

_CTX: moderngl.Context | None = None


def get_context() -> moderngl.Context:
    """Return the process-wide context, preferring OpenGL 4.3 (compute) and falling back to 3.3 and EGL."""
    global _CTX
    if _CTX is not None:
        return _CTX
    errors: list[str] = []
    backends: list[dict] = [{}] if sys.platform in ("win32", "darwin") else [{}, {"backend": "egl"}]
    for version in (430, 330):
        for kwargs in backends:
            try:
                _CTX = moderngl.create_context(standalone=True, require=version, **kwargs)
                return _CTX
            except Exception as exc:
                errors.append(f"GL {version} {kwargs or 'default'}: {exc}")
    fix = " On a server or container without a GPU, install software OpenGL: apt-get install -y libegl1 libgl1 libgl1-mesa-dri libgles2." if sys.platform.startswith("linux") else " Update the graphics driver."
    raise RuntimeError(f"Meshwork needs OpenGL 3.3 or newer to render.{fix} Tried: {'; '.join(errors)}")


def is_software() -> bool:
    """True when the processor draws the pictures, as in most containers. Path tracing then takes minutes instead of seconds."""
    name = get_context().info["GL_RENDERER"].lower()
    return any(word in name for word in ("llvmpipe", "softpipe", "swiftshader", "basic render"))


def supports_path_tracing() -> bool:
    return get_context().version_code >= 430
