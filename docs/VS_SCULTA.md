# Meshwork and Sculta

Both projects let an AI agent build 3D models without Blender. They aim at different results, and for a good share of jobs [Sculta](https://github.com/wrong-nebula/sculta) is the better pick.

Sculta figures below come from its own README. We have not benchmarked the two against each other.

| | Sculta | Meshwork |
| :-- | :-- | :-- |
| Best at | CAD-like parts, format conversion, tiny deployments | Finished, textured assets and whole scenes |
| Runtime | Rust binary, about 1.7 MB; also WebAssembly | Python 3.11+; 68 MB core install |
| Speed | About 15 ms for its 8-model suite | About 3 s from script to textured GLB for the arcade cabinet; around a minute for a final 1600×1000 image on a laptop RTX 3050 |
| GPU | Not needed | Recommended. Renders need OpenGL 3.3, or 4.3 for path tracing; software OpenGL works but is slower |
| Language | Its own pipe language | Plain Python |
| Formats | 20, including STEP | 8 written: GLB, glTF, USDZ, OBJ, STL, PLY, 3MF, STEP (flat facets, not smooth CAD surfaces) |
| Final image | Studio preview from a CPU renderer | GPU path tracer with glass, clearcoat, area lights, and sky |
| Textures | Not mentioned in its README | Procedural wood, metal, leather, stone, and drawn artwork |
| Large scenes | Points to other projects for terrain and flora | Terrain, leafy trees in three seasons, rocks, grass, and instancing; the stadium example has 7.1 million triangles |
| Agent guidance | Strict evaluation and craft lint | `forge`: a brief, six gates, and a forced visual review before export |
| License | GPL-3.0 | MIT |

## Pick Sculta when

- you need a bracket, flange, or enclosure in milliseconds
- it has to run in a browser or a small container, or render quickly without a GPU
- you need a format Meshwork does not write, or you import FBX, DAE, or VOX
- the token cost of each call matters more than the final look

## Pick Meshwork when

- the asset goes into a game, a store page, or a portfolio, so textures and lighting count
- you want LODs and a triangle budget enforced for you
- the subject is a scene, not a single part
- you want the agent to be stopped when its work looks unfinished

## Where Meshwork is behind

It is slower, larger to install, and supports fewer formats. Its STEP files are faceted, so a cylinder arrives in CAD as flat strips. It has no published cross-model benchmark yet. Animation covers joints, bones, and paths, but no face shapes or cloth physics.
