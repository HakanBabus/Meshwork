"""Shots, camera moves, captions, and the finished video."""

from __future__ import annotations

import json
import shutil
import subprocess

import numpy as np
import pytest
from PIL import Image

from meshwork import Scene, box, cylinder, mat4_translate, mat_emissive, mat_paint
from meshwork.cli import main
from meshwork.render.context import supports_path_tracing
from meshwork.render.film import _caption, _finish, find_ffmpeg
from meshwork.scene.shots import Framing

needs_ffmpeg = pytest.mark.skipif(find_ffmpeg() is None, reason="FFmpeg is not installed")


def _scene() -> Scene:
    s = Scene("lamp")
    s.add("base", box(0.4, 0.05, 0.4, bevel=0.01), mat_paint("white", (0.9, 0.9, 0.9)), pos=(0, 0.025, 0))
    s.add("post", cylinder(0.02, 0.3), mat_paint("red", (0.8, 0.1, 0.1)), pos=(0, 0.2, 0))
    s.add("bulb", box(0.1, 0.1, 0.1, bevel=0.01), mat_emissive("bulb", (1.0, 0.8, 0.4), 4.0), pos=(0, 0.39, 0))
    s.add_instances("knobs", [("knob", cylinder(0.01, 0.02), mat_paint("blue", (0.1, 0.2, 0.8)))], [mat4_translate(x, 0.06, 0.1) for x in (-0.1, 0.1)])
    s.movable("bulb", "bulb", pivot="bulb")
    s.movable("knobs", "knobs", pivot=(0, 0.06, 0.1))
    s.animate("bulb", "slide", slide=(0.3, 0, 0), seconds=1.0, ease="even")
    s.animate("knobs", "turn-loop", turn=("y", 360), seconds=0.5)
    return s


FRONT = Framing(np.array([0.0, 0.3, 2.0]), np.array([0.0, 0.2, 0.0]), 0.0)


def _path(s: Scene, **how) -> list[np.ndarray]:
    s.shot(2.0, **how)
    return [s.shots[-1].camera(FRONT, t, {}) for t in (0.0, 1.0, 2.0)]


def test_camera_moves():
    s = _scene()
    a, b, c = (m["eye"] for m in _path(s, move="orbit", amount=90))
    assert np.allclose(b, FRONT.eye) and a[0] == pytest.approx(-c[0]) and abs(a[0]) == pytest.approx(2 * np.sin(np.pi / 4))
    a, _, c = (np.linalg.norm(m["eye"] - m["target"]) for m in _path(s, move="push_in", amount=0.5))
    assert c == pytest.approx(0.5 * a)
    a, _, c = (np.linalg.norm(m["eye"] - m["target"]) for m in _path(s, move="pull_out", amount=0.5))
    assert a == pytest.approx(0.5 * c)
    a, _, c = _path(s, move="drift")
    assert c["eye"][0] - a["eye"][0] == pytest.approx(c["target"][0] - a["target"][0]) and c["eye"][0] != a["eye"][0]
    a, _, c = (m["eye"][1] for m in _path(s, move="rise", amount=1.0))
    assert a > 0.0 and c > a  # it starts low but never under the floor
    keys = [((0, 1, 3), (0, 0, 0)), ((2, 1, 2), (0, 0, 0)), ((3, 1, 0), (0, 0.5, 0))]
    for got, want in zip(_path(s, path=keys), keys):
        assert np.allclose(got["eye"], want[0]) and np.allclose(got["target"], want[1])


def test_clips_run_inside_a_shot():
    s = _scene()
    s.shot(3.0, play={"slide": 0.5, "turn-loop": 0.0})
    shot = s.shots[-1]
    assert shot.clip_times(s, 0.2) == pytest.approx({"slide": 0.0, "turn-loop": 0.2})
    assert shot.clip_times(s, 1.1) == pytest.approx({"slide": 0.6, "turn-loop": 0.1})  # loops start again
    assert shot.clip_times(s, 2.9)["slide"] == 1.0  # others hold their last pose
    s.shot(1.0, play={"slide": -5.0})
    assert s.shots[-1].clip_times(s, 0.0) == {"slide": 1.0}


def test_follow_keeps_up_with_a_moving_part():
    s = _scene()
    s.shot(1.0, focus="bulb", follow=True, play="slide")
    base = Framing(FRONT.eye, FRONT.target, 0.0, "bulb", s.parts["bulb"].center)
    moved = {"bulb": s.pose_matrices({"slide": 1.0})["bulb"]}
    assert np.allclose(s.shots[-1].camera(base, 1.0, moved)["target"] - FRONT.target, (0.3, 0, 0))


@pytest.mark.parametrize(
    ("how", "says"),
    [
        ({"mvoe": "orbit"}, "Did you mean move"),
        ({"move": "spin"}, "move is one of"),
        ({"play": "jump"}, "no animation clip"),
        ({"focus": "door"}, "nothing is named"),
        ({"view": "above"}, "view is one of"),
        ({"eye": (0, 1, 2)}, "eye and target"),
        ({"path": [(0, 1, 2)]}, "pairs"),
        ({"lighting": "moon"}, "lighting is one of"),
        ({"caption_at": "left"}, "caption_at is one of"),
        ({"zoom": 0}, "zoom"),
        ({"seconds": 0}, "seconds"),
        ({"move": "push_in", "amount": 1.0}, "below 0.98"),
    ],
)
def test_wrong_shots_are_refused_before_rendering(how, says):
    with pytest.raises((KeyError, TypeError, ValueError), match=says):
        _scene().shot(**how)


def test_wrong_films_are_refused_before_rendering(tmp_path):
    s = _scene()
    with pytest.raises(ValueError, match="no shots"):
        s.film(tmp_path / "a.mp4")
    s.shot(1.0)
    for bad, says in (({"size": "3:7"}, "size is one of"), ({"quality": "ultra"}, "quality is one of"), ({"only": 2}, "from 1 to 1"), ({"fps": 0}, "fps")):
        with pytest.raises(ValueError, match=says):
            s.film(tmp_path / "a.mp4", **bad)
    with pytest.raises(FileNotFoundError, match="no audio"):
        s.film(tmp_path / "a.mp4", audio=tmp_path / "none.mp3")
    with pytest.raises(ValueError, match="write one of"):
        s.film(tmp_path / "a.avi")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize("size", [(1080, 1920), (1920, 1080), (120, 214)])
def test_captions_fit_the_picture(size, wide, monkeypatch):
    if wide:  # fonts differ between systems, so also try letters that are 40% wider
        from meshwork.render import film

        load = film._load_font
        monkeypatch.setattr(film, "_load_font", lambda px: load(round(px * 1.4)))
    layer = _caption("Işığı gören çiçek: a rather long line that has to be broken\nsecond", "bottom", size)
    x0, y0, x1, y1 = layer.getchannel("A").getbbox()
    assert x0 > 0.03 * size[0] and x1 < 0.97 * size[0] and y0 > 0.5 * size[1] and y1 < 0.97 * size[1]
    word = _caption("Donaudampfschifffahrtsgesellschaftskapitän", "top", size).getchannel("A").getbbox()
    assert word[0] > 0 and word[2] < size[0]


def test_fades_and_captions_change_over_time():
    s = _scene()
    s.shot(2.0, fade_in=0.5, fade_out=0.5)
    grey = Image.new("RGB", (64, 64), (200, 200, 200))
    level = [np.asarray(_finish(grey, s.shots[0], t, None)).mean() for t in (0.0, 0.25, 1.0, 1.75)]
    assert level == pytest.approx([0, 100, 200, 100], abs=2)


def test_moved_parts_look_like_a_rebuilt_scene():
    """A film uploads the geometry once and only moves it. The picture has to be the same as for a scene built that way."""
    if not supports_path_tracing():
        pytest.skip("needs OpenGL 4.3")
    from meshwork.render.pathtracer import get_tracer

    s = _scene()
    moved = {n: s.pose_matrices({"slide": 1.0, "turn-loop": 0.1})[g] for n, g in s.mover_of().items()}
    cam = {"eye": (0.6, 0.6, 1.4), "target": (0.1, 0.2, 0.0), "fov": 35}
    tracer = get_tracer()
    rebuilt = np.asarray(tracer.render(s.placed(moved), [cam], (160, 120), 16, "studio_dark", ground=False)[0]).astype(int)
    still, film = (np.asarray(p).astype(int) for p in tracer.stream(s, [cam, {"at": lambda u: (cam, moved)}], (160, 120), 16, "studio_dark", ground=False))
    assert abs(rebuilt - film).mean() < 0.5
    assert abs(rebuilt - still).mean() > 2.0


def test_horizon_has_no_dark_dots():
    """With depth of field, the denoiser used to leave black dots where the floor meets the sky."""
    if not supports_path_tracing():
        pytest.skip("needs OpenGL 4.3")
    from meshwork.render.pathtracer import get_tracer

    cam = {"eye": (0.44, 0.28, 0.55), "target": (0.18, 0.172, 0.09), "fov": 34, "aperture": 0.0025}
    picture = np.asarray(get_tracer().render(_scene(), [cam], (200, 300), 4, "daylight", supersample=1)[0]).astype(int).sum(axis=2)[:, 150:]
    rows = np.median(picture, axis=1)[:, None]
    assert (picture[:60] < 0.7 * rows[:60]).sum() == 0


def test_every_quality_has_the_promised_size(tmp_path):
    s = _scene()
    s.shot(0.1)
    for quality, size in (("draft", (64, 36)), ("good", (160, 90)), ("best", (160, 90))):
        assert Image.open(s.film(tmp_path / f"{quality}.gif", size=(160, 90), quality=quality, fps=10)).size == size


def test_automatic_framing_keeps_flying_parts_in_view():
    from meshwork.render.film import _framing

    s = _scene()
    s.assemble(spread=2.0)
    s.shot(2.0)
    s.shot(2.0, play="assemble")
    still, moving = (_framing(s, shot, 16 / 9) for shot in s.shots)
    assert np.linalg.norm(moving.eye - moving.target) > 1.4 * np.linalg.norm(still.eye - still.target)


def test_storyboard_and_gif(tmp_path):
    s = _scene()
    s.shot(0.25, play="slide", caption="One")
    s.shot(0.25, view="front", move="orbit", lighting="studio_dark", hide="knobs")
    board = Image.open(s.film(tmp_path / "board.png", size=(160, 90)))
    assert board.width > 3 * 160 and np.asarray(board).std() > 10
    gif = Image.open(s.film(tmp_path / "f.gif", size=(160, 90), quality="draft", fps=8))
    assert gif.n_frames == 4 and (tmp_path / "f_board.png").exists()


@needs_ffmpeg
def test_video_with_sound(tmp_path):
    subprocess.run([find_ffmpeg(), "-loglevel", "error", "-f", "lavfi", "-i", "sine=440:duration=0.2", str(tmp_path / "a.wav")], check=True)
    s = _scene()
    s.shot(0.5, play="slide")
    out = s.film(tmp_path / "v.mp4", size="9:16", quality="draft", fps=8, audio=tmp_path / "a.wav")
    if not shutil.which("ffprobe"):
        return
    probe = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(out)], capture_output=True, text=True, check=True).stdout)
    video, sound = (next(x for x in probe["streams"] if x["codec_type"] == k) for k in ("video", "audio"))
    assert (video["width"], video["height"], video["pix_fmt"], int(video["nb_frames"])) == (432, 768, "yuv420p", 4)
    assert float(sound["duration"]) == pytest.approx(0.5, abs=0.06)  # sound shorter than the film does not cut it


def test_film_from_the_command_line(tmp_path, capsys):
    script = tmp_path / "m.py"
    script.write_text(
        "from meshwork import *\ndef build():\n    s = Scene('m')\n    s.add('a', box(.1, .1, .1, bevel=.01), mat_paint('r', (.8, .1, .1)))\n"
        "    s.movable('a', 'a', pivot='a')\n    s.animate('a', 'spin-loop', turn=('y', 360))\n    s.shot(0.2, play='spin-loop')\n    s.shot(0.2)\n    return s\n",
        encoding="utf-8",
    )
    with pytest.raises(SystemExit) as done:
        main(["film", str(script), "-o", str(tmp_path / "b.png"), "--size", "160x90", "--only", "2"])
    assert done.value.code == 0 and "STORYBOARD" in capsys.readouterr().out
    with pytest.raises(SystemExit) as done:
        main(["render", str(script), "-o", str(tmp_path / "p.png"), "--pose", "spin-loop@0.2"])
    assert done.value.code == 0 and (tmp_path / "p.png").exists()
