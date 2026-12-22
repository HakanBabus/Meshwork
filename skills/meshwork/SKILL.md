---
name: meshwork
description: Build finished, textured, watertight 3D models (game props, products, vehicles, buildings, stadiums, terrain) as Python scripts with Meshwork, and export GLB with LODs plus a path-traced hero image. Use when the user asks for a 3D model, game asset, or scene.
---

# Meshwork

One command drives the whole job. Run it, do the single `NEXT:` step it prints, run it again. Stop at `SHIPPED`.

```bash
uv run -q meshwork forge output/my_model
```

| Gate | What it checks |
| :-- | :-- |
| brief | `brief.json` names the subject, sources, real size, parts, and finishes |
| build | `model.py` runs (a wrong call prints the right signature) |
| spec | measured size, parts, and triangle budget match the brief |
| mesh | no open, non-manifold, inverted, or zero-area geometry; nothing floating |
| craft | 80+/100: no raw boxes, no visible facets, enough medium and small forms, mixed finishes, no coplanar faces that flicker |
| look | you opened `evidence.png`, wrote specific findings, and improved the part you called weakest; two rounds minimum |

Then it writes `model.glb`, `model.html`, `hero.png`, and LODs when `triangle_budget` is set.

## Rules

- Research first. Put URLs in `sources`, or `"assumption: ..."` when offline. Do not invent dimensions.
- Never lower the brief to pass a gate, and never `waive` a finding without a real reason.
- Judge the image, not the score. Gates cannot see a buried dial, mirrored text, or a wrong proportion. You can.
- Metres, Y up, ground at Y = 0, front faces +Z.
- Look at one image per round. It shows the whole model twice and four close-ups, and each round moves on to parts you have not seen. Do not render extra views unless a finding needs one.
- In `brief.json`, `kind` is `object`, `interior` (a room, open at the front), or `environment`. Name parts by thing (`sofa_seat`, `sofa_arm_l`), because close-ups frame everything that shares the first word.
- Do not read engine source. Fetch one topic when you need it: `uv run -q meshwork docs <topic>`, never `docs all`, with topics `primitives curves modifiers materials kits sockets terrain control`.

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
- Finishes: `mat_planks("oak")` for floors. `mat_metal("steel|chrome|brass|...")` `mat_wood("oak")` `mat_leather("tan")` `mat_stone("brick")` take preset names. `mat_paint(name, rgb)` `mat_solid(name, rgb, metallic=, roughness=)` `mat_emissive(name, rgb, strength)` `mat_glass(rgb)` take colours.
- Artwork: `c = TextureCanvas(w, h, bg=rgb)`, `c.text(u, v, "TEXT", size_px=)`, `c.rect(...)`, `c.to_material(name)`. Coordinates run 0 to 1 from the top left. Put it on `decal_plate(w, h, facing="+z")`, never on a flat `plane()`.
- Nature: `procedural_oak_tree(season="summer|autumn|blossom")` `procedural_pine_tree()` `procedural_bush()` `grass_tuft()` `procedural_rock()` return pieces: loop `for n, mesh, mat in pieces: s.add(n, mesh, mat)`, or pass them to `add_instances`. Lower `detail=` for forests.
- Moving parts in a game asset: `s.movable("crank", "crank_*", pivot="crank_axle")` keeps them a separate node that turns about that part. Everything else is joined by material, so do not write your own packing step.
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

Extra views when a finding needs them: `uv run -q meshwork photo model.py -o check.png --focus <part> --view rear`. Lighting: `studio studio_dark studio_white daylight overcast golden_hour evening night_stadium`.
