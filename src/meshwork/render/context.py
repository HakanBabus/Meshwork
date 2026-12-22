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
    raise RuntimeError("Meshwork needs OpenGL 3.3 or newer to render. Tried: " + "; ".join(errors))


def supports_path_tracing() -> bool:
    return get_context().version_code >= 430
