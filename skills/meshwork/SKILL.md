---
name: meshwork
description: Build finished, textured, watertight 3D models (products, props, vehicles, buildings, characters made of parts, terrain) as Python scripts with Meshwork, animate them, and export GLB, path-traced images, and video. Use when the user asks for a 3D model, scene, game asset, product animation, exploded view, or a short 3D film.
---

# Meshwork

One command drives the whole job. Run it, do the single `NEXT:` step it prints, run it again. Stop at `SHIPPED`.

```bash
uvx -q --from git+https://github.com/HakanBabus/Meshwork meshwork forge output/my_model
```

This works in any folder and needs only `git` and [uv](https://docs.astral.sh/uv/getting-started/installation/). Below, `meshwork` stands for that whole command up to `forge`. Inside a clone of the repository it is `uv run -q meshwork`. With the Meshwork MCP server, call its `forge` tool instead. If rendering fails, run `meshwork doctor`. On a slow computer, or when the user wants quick rounds, add `--fast` to every run: `evidence.png` is then a quick preview, and only the final `hero.png` is path traced.

| Gate | What it checks |
| :-- | :-- |
| brief | `brief.json` names the subject, sources, real size, parts, and finishes |
| build | `model.py` runs (a wrong call prints the right signature) |
| spec | measured size, parts, and triangle budget match the brief |
| mesh | no open, non-manifold, inverted, or zero-area geometry; nothing floating; no clip that drives a part through another or off its hinge |
| craft | 80+/100: no raw boxes, no visible facets, enough medium and small forms, mixed finishes, no coplanar faces that flicker |
| look | you opened `evidence.png`, wrote specific findings, and improved the part you called weakest; two rounds minimum |

Then it writes `model.glb` with its animation clips, `model.html` with a button for each, and `hero.png`. If the script has shots, also `storyboard.png` and the command for the video. With a `triangle_budget` it adds two LODs and `model_collision.glb`, simple convex shapes for the physics of a game.

## Rules

- Research first. Put URLs in `sources`, or `"assumption: ..."` when offline. Do not invent dimensions.
- Never lower the brief to pass a gate, and never `waive` a finding without a real reason.
- Judge the image, not the score. Gates cannot see a buried dial, mirrored text, or a wrong proportion. You can.
- Metres, Y up, ground at Y = 0, front faces +Z.
- Look at one image per round. It shows the whole model twice and four close-ups, and each round moves on to parts you have not seen. Do not render extra views unless a finding needs one.
- In `brief.json`, `kind` is `object`, `interior` (a room, open at the front), or `environment`. Name parts by thing (`sofa_seat`, `sofa_arm_l`), because close-ups go by the first word, and `sofa` in the brief also means `sofa_seat`.
- `checks` in the brief holds sizes to measure: `{"part": "leg_l", "axis": "h", "expect": 0.72, "tol": 0.02}` or `{"measure": ["seat.top", "floor.top"], "axis": "h", "expect": 0.45}`. `tol` is a share, so 0.02 is 2%. Add two or three that your sources give.
- Do not read engine source. Fetch one topic when you need it: `meshwork docs <topic>`, never `docs all`, with topics `primitives curves modifiers materials kits sockets animation terrain control`.

## Talking to the user

They want the model, not your console. Write in their language, in plain words.

- Forge output, gate names, scores, digests, JSON, and code are for you. Never paste or retell them.
- While you work, write at most one short sentence per review round, about the model: "The handle looked too thin, so I am thickening it." Say nothing when there is nothing to see.
- When it ships, show `hero.png` and write three to five short lines: what you made, its size and triangle count, links to `model.glb` and `model.html`, and what you assumed. No history of the steps.
- Always tell them about a changed brief, a waived finding, or anything unfinished. If you are stuck, say what is wrong with the model and ask one question.
- Leave the folder clean: reuse one `check.png` for extra views, and delete it and any helper scripts at the end.

## Core API

```python
from meshwork import *

def build() -> Scene:
    s = Scene("lamp")
    s.add("base", cylinder(0.09, 0.02, bevel=0.004), mat_metal("brass"))
    s.add("stem", cylinder(0.008, 0.30, bevel=0.001), mat_metal("brass"))
    s.attach("stem", "bottom", "base", "top", embed=0.002)      # sockets: top bottom left right front back center
    s.ground_all(0.0)
    return s
```

- Solids: `box(w,h,d,bevel=)` `cylinder(r,h,bevel=)` `sphere(r)` `capsule(r,h)` `torus(R,r)` `tube(ro,ri,h)`
- Shapes: `extrude(Profile2D, h, bevel=)` runs along +Y and maps profile (x, y) to (x, z). `revolve([(r,y),...])` repeats its first point last to make a ring. `sweep(profile, curve, up=(0,1,0))` keeps profile x sideways and y up, `loft_along_curve(curve, [(t, profile),...])`
- `Profile2D.rect(w,h,fillet=)` `.circle(r)` `.polygon(pts)`, then `.subtract(p)` `.union(p)` `.offset(d)`
- `Curve3D.catmull_rom(pts)` `.bezier(pts)` `.arc(r,a0,a1)` `.helix(r,h,turns)`
- Mesh: `.translate(x,y,z)` `.rotate(rx,ry,rz)` `.scale(s)` `MeshData.combine([...])` `csg_subtract(a, *b)`
- Repeats: `s.add_instances("bolts", [("head", mesh, mat)], [mat4_trs(pos=..., rot=...), ...])`
- Soft goods: `cushion(w,h,d)` (seat or back, top faces +Y) `pillow(w,h)` (faces +Z) `curtain(w,h)` (hangs down from Y = 0) `drape(path, width=)` (a throw that follows points on a surface). Pair them with `mat_fabric("linen|boucle|knit|velvet|canvas", rgb)`.
- Finishes: `mat_planks("oak")` for floors. `mat_metal("steel|chrome|brass|...")` `mat_wood("oak")` `mat_leather("tan")` `mat_stone("brick")` take preset names. For old or used things `mat_worn("painted_steel|painted_wood|varnished_wood", rgb, wear=0.4, seed=)` gives chips, rust, and scratches. `mat_paint(name, rgb)` `mat_solid(name, rgb, metallic=, roughness=)` `mat_emissive(name, rgb, strength)` `mat_glass(rgb)` take colours.
- Artwork: `c = TextureCanvas(w, h, bg=rgb)`, `c.text(u, v, "TEXT", size_px=)`, `c.rect(...)`, `c.to_material(name)`. Coordinates run 0 to 1 from the top left. Put it on `decal_plate(w, h, facing="+z")`, never on a flat `plane()`.
- Nature: `procedural_oak_tree(season="summer|autumn|blossom")` `procedural_pine_tree()` `procedural_bush()` `grass_tuft()` `procedural_rock()` return pieces: loop `for n, mesh, mat in pieces: s.add(n, mesh, mat)`, or pass them to `add_instances`. Lower `detail=` for forests.
- Do not animate unless the user asked for it. Asked means they said so: "animate", "a video", "an exploded view", "the lid should open". That a part could move is not a reason: asked for a ship, do not turn its wheel or spin its propeller. When in doubt, deliver a still model with no clips, no shots, and no `s.movable(...)`.
- Movement, for any model: `s.movable("lid", "lid_*", pivot="hinge")`, then `s.animate("lid", "open", turn=("x", -100), seconds=0.8)`. Also `slide=`, `scale=`, `parent=` for joints, keyframes, paths, bones that bend a part, `s.assemble()` for an exploded view, and video. Read `meshwork docs animation` before you use them, and list the clips in `brief.json` under `clips`. Everything that does not move is joined by material, so do not write your own packing step.
- Parts meant to interpenetrate: `allow_overlap_with={"other"}` in `s.add`.
- Everything, instances included, must really touch what holds it: a gap over 5 mm (0.2% of a small scene) fails. Sink parts 1 to 2 mm in. Use `tags={"floating_ok"}` only for things that hover, like birds or falling leaves.
- A name works once. Pass `replace=True` to swap a part.

## What separates good from amateur

1. **Edges.** Nothing real has a perfectly sharp edge. Bevel every visible solid.
2. **Three scales.** One clear silhouette, then panels, frames, and brackets, then fasteners, seams, and labels.
3. **Contrast of finish.** Put matte next to polished, with one accent colour.
4. **Depth.** Recess panels and inset screens. Flat fronts look fake.
5. **Light.** In a room, give every lamp a `mat_emissive` bulb (strength 8 to 20) and use `evening` or `golden_hour`.
6. **Story.** Labels, wear plates, and power inlets, including on the back.

Extra views when a finding needs them: `meshwork photo model.py -o check.png --focus <part> --view rear`. Lighting: `studio studio_dark studio_white daylight overcast golden_hour evening night_stadium`.
