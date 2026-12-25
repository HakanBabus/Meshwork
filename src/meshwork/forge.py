"""`meshwork forge`: one command that measures a build against its brief and blocks export until every gate passes.

Run it repeatedly. Each run checks the gates in order, stops at the first one that fails, and prints a single NEXT step.
"""

from __future__ import annotations

import difflib
import fnmatch
import hashlib
import inspect
import json
import math
import re
import time
import traceback
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .render.environment import ENVIRONMENT_NAMES
from .render.film import SIZES
from .scene.critique import RULES, critique_scene
from .scene.scene import Scene

_TODO = "TODO"
KINDS = ("object", "interior", "environment")
MAX_TOL = 0.1  # a looser size would pass almost anything
BRIEF_TEMPLATE: dict[str, Any] = {
    "subject": _TODO,
    "kind": "object",
    "sources": [],
    "size_m": {"w": 0, "h": 0, "d": 0, "tol": 0.03},
    "parts": {"silhouette": [], "structure": [], "detail": []},
    "materials": [],
    "triangle_budget": 0,
    "checks": [],
    "clips": [],
    "film_size": "16:9",
    "closeup": [],
    "lighting": "studio",
    "reference_image": "",
    "waive": {},
}
_MODEL_TEMPLATE = '''from meshwork import *


def build() -> Scene:
    scene = Scene("{name}")
    return scene
'''


def scene_digest(scene: Scene) -> str:
    """Short hash of geometry, placement, and materials. Comments and formatting do not change it."""
    h = hashlib.sha1()

    def add(mesh: Any, mat: Any, transforms: Any) -> None:
        h.update(mesh.vertices.astype(np.float32).tobytes())
        h.update(mesh.faces.tobytes())
        h.update(np.asarray(transforms, dtype=np.float32).tobytes())
        look = {k: v for k, v in vars(mat).items() if k != "custom_textures"}
        h.update(repr(sorted(look.items(), key=lambda kv: kv[0])).encode())
        for tex in mat.custom_textures or ():
            h.update(tex.tobytes())

    for name in sorted(scene.parts):
        part = scene.parts[name]
        add(part.mesh, part.material, part.transform)
    for name in sorted(scene.instances):
        grp = scene.instances[name]
        for piece in grp.pieces:
            add(piece.mesh, piece.material, grp.transforms)
        h.update(repr(grp.colors).encode())
    if scene.clips():
        h.update(repr([(n, m.patterns, m.pivot, m.parent, m.moves) for n, m in scene.moving.items()] + list(scene.skins.items())).encode())
    return h.hexdigest()[:10]


def _number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _names(x: Any) -> bool:
    return isinstance(x, list) and all(isinstance(n, str) and n for n in x)


def _read(path: Path) -> dict[str, Any]:
    """A JSON object from a file. ValueError says what is wrong with it."""
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError(f"{path.name} must hold one JSON object {{...}}, not a {type(data).__name__}")
    return data


def _check_types(b: dict[str, Any]) -> list[str]:
    """Wrong shapes in the brief, each with the right one, so that nothing further on trips over them."""
    bad = []
    size = b["size_m"]
    if not isinstance(size, dict) or not all(_number(size.get(k)) and size[k] > 0 for k in "whd"):
        bad.append('size_m: real width, height, depth in metres, like {"w": 0.4, "h": 1.2, "d": 0.4}')
    elif not _number(size.get("tol", 0.03)) or not 0 < size.get("tol", 0.03) <= MAX_TOL:
        bad.append(f"size_m.tol: a fraction above 0 and up to {MAX_TOL} (0.03 is 3%)")
    if not isinstance(b["parts"], dict) or not all(_names(v) for v in b["parts"].values()):
        bad.append('parts: lists of part names, like {"silhouette": ["body"], "structure": [...], "detail": [...]}')
    if not isinstance(b["sources"], list):
        bad.append("sources: a list of strings")
    if not _names(b["clips"] or []):
        bad.append('clips: names of the movements it needs, like ["open"], or [] when nothing moves')
    if b["film_size"] not in SIZES:
        bad.append(f"film_size: one of {', '.join(SIZES)}")
    if not isinstance(b["materials"], list):
        bad.append("materials: a list of finishes")
    if not _number(b["triangle_budget"] or 0) or (b["triangle_budget"] or 0) < 0:
        bad.append("triangle_budget: a whole number such as 30000, or 0 for no limit")
    for i, c in enumerate(b["checks"] if isinstance(b["checks"], list) else [None]):
        ok = isinstance(c, dict) and _number(c.get("expect")) and c["expect"] > 0 and _number(c.get("tol", 0.02)) and 0 < c.get("tol", 0.02) <= 2 * MAX_TOL
        if ok and "measure" in c:
            ok = _names(c["measure"]) and len(c["measure"]) == 2
        elif ok:
            ok = isinstance(c.get("part"), str) and c.get("axis") in ("w", "h", "d")
        if not ok:
            bad.append(f'checks[{i}]: {{"part": "leg", "axis": "w|h|d", "expect": 0.45, "tol": 0.02}} or {{"measure": ["a.top", "b.top"], "axis": "h", "expect": 0.3}}')
    if not isinstance(b["closeup"] or [], (str, list)) or isinstance(b["closeup"], list) and not _names(b["closeup"]):
        bad.append("closeup: a part name or a list of them")
    if b["lighting"] not in ENVIRONMENT_NAMES:
        bad.append(f"lighting: one of {', '.join(ENVIRONMENT_NAMES)}")
    waive = b["waive"] or {}
    if not isinstance(waive, dict):
        bad.append('waive: {"RULE:part": "reason"}')
    else:
        bad += [
            f'waive "{k}": name one rule ({", ".join(RULES)}) and a part, and give the reason'
            for k, why in waive.items()
            if k.split(":")[0] not in RULES or ":" not in k or not str(why or "").strip()
        ]
    return bad


def _unchecked(b: dict[str, Any]) -> str:
    """What the brief leaves unmeasured, so a pass is not mistaken for proof."""
    gaps = []
    if not b["checks"]:
        gaps.append("`checks` is empty, so only the overall size was measured")
    if b["kind"] == "object" and not b["triangle_budget"]:
        gaps.append("`triangle_budget` is 0, so there is no limit and there are no LODs")
    return f"\nNOTE: {'; '.join(gaps)}." if gaps else ""


def _check_brief(b: dict[str, Any]) -> list[str]:
    if bad := _check_types(b):
        return bad
    if not b.get("subject") or b["subject"] == _TODO:
        bad.append("subject: name the exact make, model, or standard")
    if not b.get("sources"):
        bad.append('sources: list the URLs you read, or "assumption: ..." when offline')
    for layer, need in (("silhouette", 1), ("structure", 2), ("detail", 3)):
        if len(b.get("parts", {}).get(layer, [])) < need:
            bad.append(f"parts.{layer}: at least {need} part name(s) or globs")
    if b.get("kind") not in KINDS:
        bad.append(f"kind: one of {', '.join(KINDS)}")
    if len(b.get("materials", [])) < 2:
        bad.append("materials: at least 2 real finishes")
    return bad


def _check_spec(scene: Scene, b: dict[str, Any]) -> list[str]:
    bad = []
    lo, hi = scene.bounds()
    tol = float(b["size_m"].get("tol", 0.03))
    for i, k in enumerate("whd"):
        want, got = float(b["size_m"][k]), float((hi - lo)[i])
        if abs(got - want) > tol * want:
            bad.append(f"size {k}={got:.4g} m, brief says {want:.4g} m within {tol:.0%}")
    budget = int(b.get("triangle_budget") or 0)
    if budget and scene.total_triangles() > budget:
        heavy = sorted(((p.mesh.triangle_count, n) for n, p in scene.parts.items()), reverse=True)[:3]
        worst = ", ".join(f"{n} {c:,}" for c, n in heavy)
        bad.append(f"{scene.total_triangles():,} triangles, budget is {budget:,}. Heaviest parts: {worst}")
    for layer, names in b["parts"].items():
        missing = [n for n in names if not any(scene.match_names([n, f"{n}_*"]))]  # `leg` also means leg_l and leg_r
        if missing:
            have = sorted({n.split("_")[0] for n in (*scene.parts, *scene.instances)})
            bad.append(f"{layer} parts missing: {', '.join(missing)}. The model has: {', '.join(have[:30])}")
    if missing := [c for c in b["clips"] or [] if c not in scene.clips()]:
        bad.append(f"animation clips missing: {', '.join(missing)}. Use scene.movable() and scene.animate()")
    for c in b.get("checks", []):
        want, slack = float(c["expect"]), float(c.get("tol", 0.02))
        if "measure" in c:
            label = " to ".join(c["measure"])
        else:
            label = f"{c['part']} {c['axis']}"
        try:
            if "measure" in c:
                m = scene.measure(*c["measure"])
                got = abs(m["delta_xyz"]["whd".index(c["axis"])]) if c.get("axis") else m["distance_m"]
            else:
                got = float(scene._resolve_part(c["part"]).size["whd".index(c["axis"])])
        except KeyError as exc:
            bad.append(f"check {label}: {exc.args[0]}")
            continue
        if abs(got - want) > slack * abs(want):
            bad.append(f"{label}={got:.4g} m, brief says {want:.4g} m")
    return bad


def _part_hashes(scene: Scene) -> dict[str, str]:
    out = {}
    items = [(n, [(p.mesh, p.material)], p.transform) for n, p in scene.parts.items()]
    items += [(n, [(pc.mesh, pc.material) for pc in g.pieces], g.transforms) for n, g in scene.instances.items()]
    for name, pieces, transforms in items:
        h = hashlib.sha1(np.asarray(transforms, dtype=np.float32).tobytes())
        for mesh, mat in pieces:
            h.update(mesh.vertices.astype(np.float32).tobytes())
            h.update(repr(sorted((k, v) for k, v in vars(mat).items() if k != "custom_textures")).encode())
            for tex in mat.custom_textures or ():
                h.update(tex.tobytes())
        out[name] = h.hexdigest()[:8]
    return out


def _groups(scene: Scene, every: bool = False) -> list[str]:
    """Things worth a close look, biggest first: parts that share a name prefix (`sofa_*`), without floors and walls.

    `every` adds the rest at the end: parts spread over the whole model, such as legs and screws, and large tops.
    """
    lo, hi = scene.bounds()
    whole = float(np.linalg.norm(hi - lo))
    boxes: dict[str, list[np.ndarray]] = {}
    for name, part in scene.parts.items():
        if part.mesh.triangle_count and not part.tags & {"terrain", "water"}:
            boxes.setdefault(name.split("_")[0], []).append(np.array(part.world_bounds()))
    sized = []
    for prefix, b in boxes.items():
        box = np.array([np.min([x[0] for x in b], axis=0), np.max([x[1] for x in b], axis=0)])
        edge = np.sort(box[1] - box[0])
        size = float(np.linalg.norm(edge))
        if 0.03 * whole < size < 0.62 * whole and edge[0] > 0.06 * edge[2]:  # rugs and posters read well from afar
            sized.append((size, prefix, box))
    picked: list[tuple[float, str, np.ndarray]] = []
    for item in sorted(sized, key=lambda x: -x[0]):
        box = item[2]
        same = False
        for _, _, other in picked:  # a frame around a door shows the same picture as the door
            shared = np.prod(np.clip(np.minimum(box[1], other[1]) - np.maximum(box[0], other[0]), 0, None))
            same |= bool(shared > 0.5 * max(np.prod(box[1] - box[0]), np.prod(other[1] - other[0])))
        if not same:
            picked.append(item)
    names = [prefix for _, prefix, _ in picked]
    if every:
        sizes = {p: max(float(np.prod(np.sort(x[1] - x[0])[1:])) for x in b) for p, b in boxes.items()}
        names += sorted((p for p in boxes if p not in {s[1] for s in sized}), key=lambda p: -sizes[p])
    return names


def _spot(scene: Scene, focus: str, turn: int = 0) -> tuple[str, Any, Any]:
    """Where to point a close-up: `(focus, box, view)`. Parts spread over the model are shown by one of them, a large part by a piece.

    `turn` picks the next best part, for when the first is out of sight.
    """
    from .render.pathtracer import VIEWS

    lo, hi = scene.bounds()
    whole = float(np.linalg.norm(hi - lo))
    parts, _ = scene.match_names(focus.split(".", 1)[0])
    if not parts:
        return focus, None, "hero"
    boxes = {n: np.array(scene.parts[n].world_bounds()) for n in parts}
    union = np.array([np.min([b[0] for b in boxes.values()], axis=0), np.max([b[1] for b in boxes.values()], axis=0)])
    if np.linalg.norm(union[1] - union[0]) < 0.5 * whole:
        return focus, None, "hero"
    prefixes = sorted({n.split("_")[0] for n in scene.parts})
    view: Any = ("hero", "hero_left")[prefixes.index(parts[0].split("_")[0]) % 2]  # not every tile at the same corner
    toward = np.asarray(VIEWS[view], dtype=np.float64)
    ranked = sorted(boxes, key=lambda n: -float(boxes[n].mean(axis=0) @ toward))
    name = ranked[min(turn, len(ranked) - 1)]
    box = boxes[name]
    half, reach = (box[1] - box[0]) / 2, 0.15 * whole
    if half[1] < 0.2 * min(half[0], half[2]) and box[1][1] > hi[1] - 0.1 * (hi[1] - lo[1]):
        view = (0.35, 1.0, 0.75)  # a table top is read from above
        reach *= 1.4
    centre = box.mean(axis=0) + np.sign(toward) * np.clip(half - reach, 0, None) * 0.7
    half = np.clip(half, 0.05 * whole, reach)  # keep some surroundings around a screw
    return name, (centre - half, centre + half), view


def _pattern(scene: Scene, prefix: str) -> str:
    return prefix if prefix in scene.parts and not any(n.startswith(prefix + "_") for n in scene.parts) else f"{prefix}*"


def _plan_shots(scene: Scene, brief: dict[str, Any], seen: list[str]) -> list[tuple[str, str | None]]:
    """`(label, focus)` tiles for the evidence sheet. Things that were not shown in earlier rounds come first."""
    kind = brief["kind"]
    second = {"object": "REAR", "interior": "EYE LEVEL", "environment": "LOW"}[kind]
    asked = brief.get("closeup") or []
    asked = [asked] if isinstance(asked, str) else list(asked)
    asked = [a for a in asked if any(scene.match_names(a.split(".", 1)[0]))]
    groups = _groups(scene, every=kind == "object")
    fresh = [g for g in groups if g not in seen]
    room = 3 if brief.get("reference_image") else 4
    picks = asked[:2] if fresh else asked[:room]
    covered = {a.split("_")[0].rstrip("*") for a in picks}
    for g in fresh + [g for g in groups if g in seen]:
        if len(picks) < room and g not in covered:
            picks.append(_pattern(scene, g))
            covered.add(g)
    if len(picks) < 2:
        picks += [n for n in brief["parts"]["detail"] if n not in picks][: 2 - len(picks)]
    return [("HERO", None), (second, None), *((f"CLOSE: {p}", p) for p in picks)]


def _camera(scene: Scene, brief: dict[str, Any], label: str, focus: str | None, aspect: float) -> dict[str, Any]:
    from .render.pathtracer import best_view, frame_subject

    own = brief.get("camera") or {}
    if label == "HERO" and own.get("eye"):
        target = own.get("target") or np.mean(scene.bounds(), axis=0)
        return {"eye": np.array(own["eye"], dtype=float), "target": np.array(target, dtype=float), "fov": float(own.get("fov", 35))}
    if label == "EYE LEVEL":  # a person standing at the open side of the room
        lo, hi = scene.bounds()
        size = hi - lo
        eye = np.array([lo[0] + 0.66 * size[0], lo[1] + min(1.55, 0.7 * size[1]), hi[2] + 0.10 * size[2]])
        return {"eye": eye, "target": np.array([lo[0] + 0.42 * size[0], lo[1] + 0.30 * size[1], lo[2] + 0.25 * size[2]]), "fov": 50.0}
    score = 1.0
    if focus:
        score, tried = -1.0, set()
        for turn in range(5):
            name, box, view = _spot(scene, focus, turn) if brief["kind"] == "object" else (focus, None, "hero")
            if name in tried:
                break
            tried.add(name)
            view_of, sight = best_view(scene, name, view, 30.0, aspect, margin=1.3, from_front=brief["kind"] == "interior", box=box)
            if sight > score:
                (eye, target), score = view_of, sight
            if score >= 0.5:
                break
    else:
        eye, target = frame_subject(scene, {"HERO": "hero", "REAR": "rear", "LOW": "low"}[label], 30.0, aspect)
    return {"eye": eye, "target": target, "fov": 30.0, **({"sight": score} if focus else {})}


def _evidence(scene: Scene, brief: dict[str, Any], root: Path, path: Path) -> str:
    """One compact image: the whole model twice, then close-ups, plus the reference picture when the brief has one."""
    from .render.context import supports_path_tracing
    from .render.pathtracer import get_tracer
    from .render.sheets import _draw_panel_label, _get_renderer, _load_font

    w, h = 640, 440
    plan = brief.get("_shots") or _plan_shots(scene, brief, [])
    lighting = brief.get("lighting", "studio")
    clips = list(scene.clips())[:4]  # every movement at its widest point
    posed = [scene.posed(c) for c in clips]
    cameras = [_camera(p, {**brief, "camera": None}, "HERO", None, w / h) for p in posed]
    names = [f"CLIP: {c}" for c in clips]
    shots, labels = [], []
    for label, focus in plan:
        cam = _camera(scene, brief, label, focus, w / h)
        if focus and cam.pop("sight", 1.0) < 0.3:  # inside something: look when a clip has it open
            opened = [(_camera(p, brief, label, focus, w / h), p, c) for p, c in zip(posed, clips)]
            opened = [(k.pop("sight", 1.0), i, k, p, c) for i, (k, p, c) in enumerate(opened)]
            best = max(opened, default=None, key=lambda x: x[0])
            if best and best[0] >= 0.3:
                cameras.append(best[2])
                posed.append(best[3])
                names.append(f"{label} ({best[4]})")
                continue
            label += " (HIDDEN: check it with hide=)"
        shots.append(cam)
        labels.append(label)
    if supports_path_tracing() and not brief.get("_fast"):
        images, kind = get_tracer().render(scene, shots, (w, h), 24, lighting, bounces=6), "path traced"
        images += [get_tracer().render(p, [c], (w, h), 24, lighting, bounces=6)[0] for p, c in zip(posed, cameras)]
    else:
        images, kind = _get_renderer().render_views(scene, shots, w, h, lighting=lighting)[0], "raster"
        images += [_get_renderer().render_views(p, [c], w, h, lighting=lighting)[0][0] for p, c in zip(posed, cameras)]
    labels += names
    ref = root / brief["reference_image"] if brief.get("reference_image") else None
    if ref is not None and ref.is_file():
        pic = Image.open(ref).convert("RGB")
        pic.thumbnail((w, h))
        tile = Image.new("RGB", (w, h), (20, 20, 22))
        tile.paste(pic, ((w - pic.width) // 2, (h - pic.height) // 2))
        images.insert(0, tile)
        labels.insert(0, "REFERENCE")
    cols = 2
    rows = -(-len(images) // cols)
    sheet = Image.new("RGB", (cols * w, rows * h), (20, 20, 22))
    for i, (im, label) in enumerate(zip(images, labels)):
        _draw_panel_label(im, label, _load_font(14))
        sheet.paste(im, ((i % cols) * w, (i // cols) * h))
    sheet.save(path)
    return kind


def _api_hint(exc: BaseException) -> list[str]:
    """For a wrong name or argument, return the real one, so nobody has to open the docs for it."""
    import meshwork

    from .core.curves import Curve3D
    from .core.mesh import MeshData
    from .core.profiles import Profile2D
    from .materials.canvas import TextureCanvas

    if isinstance(exc, NameError) and getattr(exc, "name", None):
        close = difflib.get_close_matches(exc.name, meshwork.__all__, 3, 0.5)
        close += [n for n in meshwork.__all__ if n in exc.name and n not in close]
        return [f"did you mean: {', '.join(close)}?"] if close else []
    if isinstance(exc, AttributeError) and getattr(exc, "name", None) and exc.obj is not None:
        close = difflib.get_close_matches(exc.name, [n for n in dir(exc.obj) if n[0] != "_"], 3, 0.5)
        return [f"did you mean: {', '.join(close)}?"] if close else []
    called = re.match(r"([\w.]+)\(\)", str(exc)) if isinstance(exc, TypeError) else None
    if called:
        owner, _, name = called.group(1).rpartition(".")
        homes = {c.__name__: c for c in (Curve3D, MeshData, Profile2D, Scene, TextureCanvas)}
        fn = getattr(homes.get(owner.split(".")[-1], meshwork), name, None)
        if callable(fn):
            return [f"signature: {name}{inspect.signature(fn)}".replace("'", "")]
    return []


def explain(exc: BaseException, source: str | Path | None = None, code: str = "") -> list[str]:
    """An error as short lines: where in the script, what, and the right name or signature when there is one."""
    lines = []
    frames = [f for f in traceback.extract_tb(exc.__traceback__) if source is not None and f.filename == str(source)]
    if frames:
        number = frames[-1].lineno or 0
        text = frames[-1].line or (code.splitlines()[number - 1].strip() if 0 < number <= len(code.splitlines()) else "")
        lines.append(f"{Path(str(source)).name}:{number}: {text}")
    message = str(exc.args[0]) if isinstance(exc, KeyError) and exc.args else str(exc)
    return [*lines, f"{type(exc).__name__}: {message}", *_api_hint(exc)]


def run_forge(directory: str | Path, ship: bool = True, fast: bool = False) -> tuple[int, str]:
    """Advance a build one step. Returns `(exit_code, message)`; 0 means shipped, 1 means there is a NEXT step.

    `fast` draws `evidence.png` with the preview renderer. The final `hero.png` is path traced either way.
    """
    from . import load_scene_script

    root = Path(directory)
    brief_p, model_p, review_p, state_p = (root / n for n in ("brief.json", "model.py", "review.json", ".forge.json"))
    passed: list[str] = []

    def stop(gate: str, problems: list[str], step: str) -> tuple[int, str]:
        shown = [f"  - {p}" for p in problems[:6]]
        if len(problems) > 6:
            shown.append(f"  ... {len(problems) - 6} more")
        return 1, "\n".join([f"{' > '.join([*passed, gate.upper() + ' FAIL'])}", *shown, f"NEXT: {step}"])

    if not brief_p.exists():
        root.mkdir(parents=True, exist_ok=True)
        brief_p.write_text(json.dumps(BRIEF_TEMPLATE, indent=2), encoding="utf-8")
        if not model_p.exists():
            model_p.write_text(_MODEL_TEMPLATE.format(name=root.resolve().name), encoding="utf-8")
        return 1, f"CREATED {brief_p}\nNEXT: research the subject, then fill in brief.json."

    try:
        brief = {**BRIEF_TEMPLATE, **_read(brief_p)}
    except ValueError as exc:
        return stop("brief", [str(exc)], "fix the JSON in brief.json.")
    if problems := _check_brief(brief):
        return stop("brief", problems, "complete brief.json from real sources.")
    passed.append("brief")

    t0 = time.perf_counter()
    try:
        with warnings.catch_warnings(record=True) as heard:
            warnings.simplefilter("always", UserWarning)
            scene = load_scene_script(model_p)
        if not scene.total_triangles():
            raise ValueError("build() returned an empty scene")
    except Exception as exc:
        lines = explain(exc, model_p.resolve())
        return stop("build", lines if len(lines) > 1 else ["model.py", *lines], "fix model.py.")
    passed.append(f"build {time.perf_counter() - t0:.1f}s")
    advice = "".join(f"\nNOTE: {model_p.name}:{w.lineno}: {w.message}" for w in heard[:4] if issubclass(w.category, UserWarning))

    if problems := _check_spec(scene, brief):
        return stop("spec", problems, "make model.py match the brief. Change the brief only if a source proves it wrong.")
    passed.append("spec")
    pledge = {k: brief[k] for k in ("size_m", "triangle_budget")}

    report = scene.audit()
    if not report.passed:
        return stop("mesh", [f"{i.code} {i.part}: {i.message} {i.suggestion}" for i in report.issues], "fix the geometry in model.py.")
    passed.append("mesh")

    craft = critique_scene(scene, brief.get("waive"))
    if not craft.passed:
        return stop(
            f"craft {craft.score}/100",
            [f"-{n.points} {n.rule} {n.part}: {n.message}" for n in craft.notes],
            'raise the score to 80. If a finding is deliberate, add "RULE:part": "reason" to waive.',
        )
    passed.append(f"craft {craft.score}")

    digest = scene_digest(scene)
    try:
        state = {"rounds": [], **_read(state_p)} if state_p.exists() else {"rounds": []}
    except ValueError:  # a run was cut off while saving: start the reviews over
        state = {"rounds": []}
    first = state.setdefault("pledge", pledge)
    sheet = root / "evidence.png"
    try:
        review = _read(review_p) if review_p.exists() else {}
    except ValueError as exc:
        return stop("look", [str(exc)], "fix the JSON in review.json.")
    for key in ("findings", "weakest"):  # one string means a list of one
        value = review.get(key) or []
        review[key] = value if isinstance(value, list) else [value]
    findings = [f for f in review["findings"] if len(str(f).strip()) >= 12]
    seen = state.get("evidence")
    if seen and seen != digest and review.get("digest") == seen and seen not in state["rounds"] and len(findings) >= 3:
        old = state.get("parts", {})
        state["weak"] = {n: old[n] for w in review.get("weakest", []) for n in fnmatch.filter(old, str(w))}
        state["weak_at"] = seen
        state["rounds"].append(seen)  # the model was fixed straight after the review, before forge ran again
    weak = state.get("weak", {})
    if weak and digest != state.get("weak_at"):
        now = _part_hashes(scene)
        same = sorted(n for n, old in weak.items() if now.get(n) == old)
        if len(same) == len(weak):
            return stop("look", [f"you called {', '.join(same[:4])} the weakest, but it is unchanged"], "improve that first: shape, proportions, material, or detail.")
    look = [digest, brief["lighting"], brief["kind"], brief["closeup"], brief.get("camera")]
    redo = state.get("fast", False) and not fast and review.get("digest") != digest  # a preview nobody judged yet: draw it properly
    if state.get("evidence") != digest or state.get("look", look) != look or redo or not sheet.exists():
        shots = _plan_shots(scene, brief, state.get("seen", []))
        _evidence(scene, {**brief, "_shots": shots, "_fast": fast}, root, sheet)
        state["seen"] = sorted({*state.get("seen", []), *(f.split("_")[0].rstrip("*") for _, f in shots if f)})
        state["evidence"], state["look"], state["parts"], state["fast"] = digest, look, _part_hashes(scene), fast
        state_p.write_text(json.dumps(state), encoding="utf-8")
    if review.get("digest") != digest:
        return stop(
            "look",
            [f"{sheet} is waiting for review (digest {digest}, round {len(state['rounds']) + 1})"],
            f'open evidence.png, judge every tile as if a stranger made it, and write review.json: {{"digest": "{digest}", "findings": ["what is wrong and where", ...], "weakest": ["part name", ...], "verdict": "iterate" or "ship"}}.' + ("\nNOTE: this is a fast preview. Judge shape, proportions, and placement; glass, reflections, and light show only in hero.png." if state.get("fast") else "") + ("" if state["rounds"] else _unchecked(brief)) + advice,
        )
    if digest not in state["rounds"]:
        if not state["rounds"] and len(findings) < 3:
            return stop("look", ["the first round needs 3 specific findings"], "look again at silhouette, proportions, joints, and materials.")
        weakest = [n for w in review.get("weakest", []) for group in scene.match_names(str(w)) for n in group]
        if not state["rounds"] and not weakest:
            return stop("look", ['"weakest" must name at least one part that looks cheapest'], 'add "weakest": ["part name"] to review.json. Forge checks that it changes.')
        if review.get("verdict") != "ship" and weakest:
            hashes = _part_hashes(scene)
            state["weak"], state["weak_at"] = {n: hashes[n] for n in weakest}, digest
        state["rounds"].append(digest)
        state_p.write_text(json.dumps(state), encoding="utf-8")
    if review.get("verdict") != "ship" or len(state["rounds"]) < 2:
        return stop("look", [str(f) for f in findings] or ["one more round is required"], "fix these findings in model.py, then run forge again.")
    passed.append(f"look x{len(state['rounds'])}")

    if ship:
        from .io.collision import collision_scene
        from .io.exporter import simplify_scene
        from .io.formats import draw_calls
        from .io.viewer import write_html_viewer
        from .render.context import supports_path_tracing

        glb = scene.export(root / "model.glb", merge=True)
        write_html_viewer(glb, title=brief["subject"])
        lods = ""
        if brief.get("triangle_budget"):  # a budget marks a game asset
            for level, ratio, texture_limit in ((1, 0.5, 1024), (2, 0.2, 512)):
                slim = simplify_scene(scene, ratio)
                slim.export(root / f"model_lod{level}.glb", texture_limit, merge=True)
                lods += f" | model_lod{level}.glb {slim.total_triangles():,}"
            shapes = collision_scene(scene)
            if shapes.parts:
                shapes.export(root / "model_collision.glb")
                lods += f" | model_collision.glb {len(shapes.parts)} convex shapes"
        hero = root / "hero.png"
        if supports_path_tracing():
            scene.photo(hero, lighting=brief["lighting"], **(_camera(scene, brief, "HERO", None, 1.6)))
        else:
            scene.render(hero, mode="hero", lighting=brief["lighting"])
        if scene.clips():
            lods += f" | clips: {', '.join(scene.clips())}"
        if scene.shots:
            scene.film(root / "storyboard.png", size=brief["film_size"], lighting=brief["lighting"])
            lods += f"\nstoryboard.png shows the {len(scene.shots)} shots. For the video run: meshwork film {model_p.as_posix()} -o {(root / 'film.mp4').as_posix()} --size {brief['film_size']} --lighting {brief['lighting']} --quality draft, then good"
        return 0, f"{' > '.join(passed)} > SHIPPED\n{glb} | model.html | hero.png | {scene.total_triangles():,} triangles, {draw_calls(glb)} draw calls{lods}\nNEXT: show the user hero.png and say in a few plain lines what you made. Keep these logs out of the chat.{_unchecked(brief)}{advice}" + (
            f"\nNOTE: the brief changed after the first look. It was {json.dumps(first)}. Tell the user why." if first != pledge else ""
        )
    return 0, f"{' > '.join(passed)} > READY"
