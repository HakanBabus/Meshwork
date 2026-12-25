"""Turns the shots of a scene into a video, with motion blur, captions, fades, and sound."""

from __future__ import annotations

import itertools
import shutil
import subprocess
import tempfile
import time
from collections.abc import Callable, Iterator
from copy import copy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from ..core.math3d import as_vec3
from ..materials.canvas import _load_font
from ..scene.scene import Scene
from ..scene.shots import Framing, Shot
from .context import supports_path_tracing
from .pathtracer import clear_view, frame_subject, get_tracer

SIZES = {"9:16": (1080, 1920), "16:9": (1920, 1080), "1:1": (1080, 1080), "4:5": (1080, 1350), "21:9": (2560, 1080)}
# share of the full size in the file, the same while rendering, light samples per pixel, light bounces
QUALITIES = {"draft": (0.4, 0.4, 4, 4), "good": (1.0, 2 / 3, 8, 5), "best": (1.0, 1.0, 16, 6)}
FORMATS = (".mp4", ".mov", ".gif", ".webp", ".png")
SHUTTER = 0.5  # share of a frame during which the shutter is open, as in cinema


def find_ffmpeg() -> str | None:
    """FFmpeg on the PATH, or the one that comes with the Python package `imageio-ffmpeg`."""
    if found := shutil.which("ffmpeg"):
        return found
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        return None


class _Encoder:
    """Pictures go straight into FFmpeg, so a long film needs no memory or disk space of its own."""

    def __init__(self, path: Path, size: tuple[int, int], fps: int, seconds: float, audio: Path | None) -> None:
        tool = find_ffmpeg()
        if tool is None:
            from ..firstrun import install_hint

            raise RuntimeError(f"Writing {path.suffix} needs FFmpeg. {install_hint('imageio-ffmpeg')}. A .gif or .webp works without it.")
        cmd = [tool, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}", "-r", str(fps), "-i", "-"]
        if audio is not None:
            cmd += ["-i", str(audio), "-map", "0:v", "-map", "1:a:0", "-af", f"apad,afade=t=out:st={max(seconds - 0.8, 0.0):.3f}:d=0.8", "-c:a", "aac", "-b:a", "192k", "-t", f"{seconds:.3f}"]
        cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", "17", "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-pix_fmt", "yuv420p"]
        cmd += ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-movflags", "+faststart", str(path)]
        self.size = size
        self.log = tempfile.TemporaryFile()
        self.run = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self.log)

    def _fail(self) -> None:
        self.run.wait()
        self.log.seek(0)
        raise RuntimeError("FFmpeg stopped: " + self.log.read().decode(errors="replace").strip()[-400:])

    def add(self, picture: Image.Image) -> None:
        if picture.size != self.size:  # raw video has no frame borders, so one wrong size would ruin everything after it
            raise RuntimeError(f"a picture of {picture.size} does not belong in a film of {self.size}")
        try:
            self.run.stdin.write(picture.tobytes())  # type: ignore[union-attr]
        except OSError:
            self._fail()

    def close(self) -> None:
        try:
            self.run.stdin.close()  # type: ignore[union-attr]
        except OSError:
            pass
        if self.run.wait():
            self._fail()
        self.log.close()

    def abort(self) -> None:
        self.run.kill()
        self.run.wait()
        self.log.close()


def _caption(text: str, spot: str, size: tuple[int, int]) -> Image.Image:
    """White text with a dark edge, clear of the buttons that phone apps draw over a tall video."""
    w, h = size
    tall = h > w
    px = round(min(w, h) * (0.074 if tall else 0.055))
    layer = Image.new("RGBA", size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    while True:
        font = _load_font(px)
        lines: list[str] = []
        for block in text.split("\n"):
            line = ""
            words = block.split()
            if px <= 5:  # as small as it gets, so a word that is still too wide is broken
                fit = max(int(0.82 * w / max(draw.textlength("M", font=font), 1.0)), 1)
                words = [word[i : i + fit] for word in words for i in range(0, len(word), fit)] if any(draw.textlength(x, font=font) > 0.86 * w for x in words) else words
            for word in words:
                longer = f"{line} {word}".strip()
                if line and draw.textlength(longer, font=font) > 0.82 * w:
                    lines.append(line)
                    line = word
                else:
                    line = longer
            lines.append(line)
        if px <= 5 or max(draw.textlength(row, font=font) for row in lines) <= 0.86 * w:
            break
        px = max(int(px * 0.9), 5)
    step = 1.22 * px
    y = h * {"top": 0.17 if tall else 0.12, "middle": 0.5, "bottom": 0.72 if tall else 0.87}[spot] - step * (len(lines) - 1) / 2
    for row in lines:
        draw.text((w / 2, y), row, font=font, anchor="mm", fill=(255, 255, 255, 255), stroke_width=max(px // 11, 1), stroke_fill=(12, 12, 16, 235))
        y += step
    return layer


def _finish(picture: Image.Image, shot: Shot, t: float, caption: Image.Image | None) -> Image.Image:
    """Caption and fades on top of a rendered picture."""
    light = 1.0
    if shot.fade_in:
        light *= min(t / shot.fade_in, 1.0)
    if shot.fade_out:
        light *= min(max(shot.seconds - t, 0.0) / shot.fade_out, 1.0)
    if light < 1.0:
        picture = Image.fromarray((np.asarray(picture) * light).astype(np.uint8))
    if caption is not None:
        show = min(t / 0.2, max(shot.seconds - t, 0.0) / 0.15, 1.0)
        if show > 0.0:
            mask = caption.getchannel("A").point(lambda a: int(a * show))
            picture = picture.copy()
            picture.paste(caption.convert("RGB"), (0, 0), mask)
    return picture


def _framing(scene: Scene, shot: Shot, aspect: float) -> Framing:
    floor = float(scene.bounds()[0][1])
    owner = scene.mover_of()
    leader = next((n for n in scene.match_names(shot.focus)[0] if n in owner), "") if shot.follow and shot.focus else ""
    centre = scene.parts[leader].center if leader else None
    if shot.eye is not None:
        return Framing(as_vec3(shot.eye), as_vec3(shot.target), floor, leader, centre)
    if not shot.focus:  # keep in view whatever flies or opens during the shot
        poses = [scene.pose_matrices(shot.clip_times(scene, shot.seconds * u)) for u in (0.0, 0.25, 0.5, 0.75, 1.0)] if shot.play else []
        boxes = np.array([scene.bounds(), *(scene.placed(scene.moved_by(p)).bounds() for p in poses)])
        room = SimpleNamespace(bounds=lambda: (boxes[:, 0].min(axis=0), boxes[:, 1].max(axis=0)))
        eye, target = frame_subject(room, shot.view, shot.fov, aspect)  # type: ignore[arg-type]
    elif isinstance(shot.view, str):
        eye, target = clear_view(scene, shot.focus, shot.view, shot.fov, aspect)
    else:
        eye, target = frame_subject(scene, shot.view, shot.fov, aspect, shot.focus)
    return Framing(target + (eye - target) / shot.zoom, target, floor, leader, centre)


def _pictures(scene: Scene, shots: list[tuple[Shot, list[float]]], size: tuple[int, int], quality: str, lighting: str, fps: int) -> Iterator[Image.Image]:
    """Every picture of every shot, without captions. Shots with the same light and the same hidden parts share one upload."""
    _, _, samples, bounces = QUALITIES[quality]
    scene = copy(scene)
    scene.moving = {k: replace(m, pivot=tuple(scene.pivot_point(m.pivot))) for k, m in scene.moving.items()}  # looked up once
    owner = scene.mover_of()

    def moment(shot: Shot, base: Framing, t: float) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        pose = scene.pose_matrices(shot.clip_times(scene, t))
        moved = {n: pose[label] if (label := owner.get(n)) else np.stack([pose[j] for j in scene.skins[n].joints]) for n in [*owner, *scene.skins]}
        return shot.camera(base, t, moved), moved

    if not supports_path_tracing():
        from .sheets import _get_renderer

        for shot, times in shots:
            base = _framing(scene, shot, size[0] / size[1])
            for t in times:
                camera, moved = moment(shot, base, t)
                yield _get_renderer().render_views(scene.placed(moved), [camera], *size, lighting=shot.lighting or lighting, hide=shot.hide)[0][0]
        return

    def frames(group: list[tuple[Shot, list[float]]]) -> Iterator[dict[str, Any]]:
        for shot, times in group:
            base = _framing(scene, shot, size[0] / size[1])
            for t in times:
                yield {"at": lambda u, shot=shot, base=base, t=t: moment(shot, base, t + u * SHUTTER / fps), "exposure": shot.exposure}

    for (light, hide), group in itertools.groupby(shots, key=lambda item: (item[0].lighting or lighting, tuple(item[0].hide or ()))):
        yield from get_tracer().stream(scene, frames(list(group)), size, samples, light, bounces=bounces, supersample=1, hide=hide)


def _board(rows: list[tuple[str, list[Image.Image]]]) -> Image.Image:
    """One row per shot: its beginning, middle, and end."""
    from .sheets import _draw_panel_label

    w, h = rows[0][1][0].size
    columns = 2 if len(rows) > 1 and h > w else 1
    deep = -(-len(rows) // columns)
    board = Image.new("RGB", (columns * (3 * w + 12), deep * (h + 8)), (18, 18, 20))
    for i, (label, pictures) in enumerate(rows):
        x0, y0 = (i // deep) * (3 * w + 12), (i % deep) * (h + 8)
        for k, picture in enumerate(pictures):
            tile = picture.copy()
            if not k:
                _draw_panel_label(tile, label, _load_font(13))
            board.paste(tile, (x0 + k * w, y0))
    return board


def render_film(
    scene: Scene,
    path: str | Path,
    size: str | tuple[int, int] = "16:9",
    quality: str = "good",
    fps: int = 24,
    lighting: str = "studio",
    audio: str | Path | None = None,
    only: int | list[int] | None = None,
    progress: Callable[[str], None] | None = None,
) -> Path:
    """Render `scene.shots` to .mp4, .mov, .gif, or .webp. A .png gives a storyboard: the start, middle, and end of every shot.

    `size` is 9:16, 16:9, 1:1, 4:5, 21:9, or (width, height). `quality` is draft, good, or best. `only` picks shots by number, from 1.
    A video gets its storyboard next to it, as `<name>_board.png`.
    """
    out = Path(path)
    kind = out.suffix.lower()
    if kind not in FORMATS:
        raise ValueError(f"film(): write one of {', '.join(FORMATS)}, not '{kind}'")
    if quality not in QUALITIES:
        raise ValueError(f"film(): quality is one of {', '.join(QUALITIES)}, not {quality!r}")
    if isinstance(size, str) and size not in SIZES:
        raise ValueError(f"film(): size is one of {', '.join(SIZES)} or (width, height), not {size!r}")
    if not 1 <= int(fps) <= 120:
        raise ValueError(f"film(): fps must be between 1 and 120, got {fps}")
    if not scene.shots:
        raise ValueError("film(): the scene has no shots. Add some, like scene.shot(3, move='orbit')")
    sound = Path(audio) if audio else None
    if sound is not None and not sound.is_file():
        raise FileNotFoundError(f"film(): no audio file at {sound}")
    numbers = range(1, len(scene.shots) + 1) if only is None else [only] if isinstance(only, int) else list(only)
    if not numbers or min(numbers) < 1 or max(numbers) > len(scene.shots):
        raise ValueError(f"film(): only takes shot numbers from 1 to {len(scene.shots)}")
    shots = [scene.shots[n - 1] for n in numbers]

    full = np.array(SIZES[size] if isinstance(size, str) else size, dtype=float)
    shares = (540.0 / max(full),) * 2 if kind == ".png" else QUALITIES[quality][:2]
    (w, h), traced = [tuple(max(int(round(x * share / 2)) * 2, 32) for x in full) for share in shares]  # video needs even sizes
    if kind == ".png":
        plan = [(s, [0.0, s.seconds / 2, max(s.seconds - 1.0 / fps, 0.0)]) for s in shots]
    else:
        plan = [(s, [i / fps for i in range(max(round(s.seconds * fps), 1))]) for s in shots]
    total = sum(len(times) for _, times in plan)
    out.parent.mkdir(parents=True, exist_ok=True)

    encoder = _Encoder(out, (w, h), int(fps), total / fps, sound) if kind in (".mp4", ".mov") else None
    kept: list[Image.Image] = []
    rows: list[tuple[str, list[Image.Image]]] = []
    done, clock, t0 = 0, 0.0, time.perf_counter()
    pictures = _pictures(scene, plan, traced, "draft" if kind == ".png" else quality, lighting, int(fps))
    try:
        for number, (shot, times) in zip(numbers, plan):
            text = _caption(shot.caption, shot.caption_at, (w, h)) if shot.caption else None
            marks = {0, len(times) // 2, len(times) - 1}
            row: list[Image.Image] = []
            for i, t in enumerate(times):
                # The board shows its first and last picture without the fade, or they would be black.
                raw = next(pictures)
                if raw.size != (w, h):
                    raw = raw.resize((w, h), Image.LANCZOS)
                picture = _finish(raw, shot, t, text)
                if i in marks:
                    small = _finish(raw, shot, min(max(t, shot.fade_in, 0.2), max(shot.seconds - shot.fade_out - 0.15, 0.0)), text).copy()  # it may be `raw` itself
                    small.thumbnail((540, 540))
                    row.append(small)
                if encoder is not None:
                    encoder.add(picture)
                elif kind != ".png":
                    kept.append(picture)
                done += 1
                if progress and (done == 5 or done % 50 == 0) and done < total:
                    spent = time.perf_counter() - t0
                    progress(f"{done}/{total} pictures, about {spent / done * (total - done):.0f}s left")
            row += [row[-1]] * (3 - len(row))
            rows.append((f"{number}  {clock:.1f}s", row))
            clock += shot.seconds
        if encoder is not None:
            encoder.close()
    except BaseException:
        if encoder is not None:
            encoder.abort()
        raise
    finally:
        pictures.close()  # type: ignore[attr-defined]
    board = _board(rows)
    if kind == ".png":
        board.save(out)
    else:
        if kept:
            kept[0].save(out, save_all=True, append_images=kept[1:], duration=round(1000 / fps), loop=0, **({"quality": 85} if kind == ".webp" else {}))
        board.save(out.with_name(f"{out.stem}_board.png"))
    scene.metadata["last_film"] = {"seconds": round(time.perf_counter() - t0, 1), "pictures": total, "size": (w, h), "length": round(clock, 2)}
    return out
