# Meshwork Architecture (`ARCHITECTURE.md`)

## 1. Why an Agent-Native 3D Engine?
Meshwork targets procedural assets and environments that agents can assemble, inspect at multiple scales, and export with materials. The comparison with Sculta v0.4.7 depends on the output the agent needs.

| Workflow | Sculta core | Meshwork |
| :--- | :--- | :--- |
| Mechanical solids | Declarative Pipe language, semantic face and edge selectors, units, strict manifold checks, STEP and 3MF export | Python API, Manifold3D booleans, float32 topology checks, mesh, 3MF, USDZ, and faceted STEP export |
| Part placement | Relational placement, alignment and clearance queries | Named mating frames via `attach`, `seat_on`, and `align`. Curves can expose `start`, `mid`, and `end` sockets. |
| Props and environments | Polyhedral primitives, sweeps, lofts and subdivision. World generation and full PBR rendering have separate companion tools. | Parallel-transport sweeps, lofts, Loop subdivision, SDF, eroded terrain and GPU-instanced scatter with procedural PBR maps |
| Inspection | CPU studio previews, section queries, engineering SVG drawings and assembly lint | GPU PBR, Part-ID, cutaways, minimaps, isolated assets, free cameras and tours. Spatial audit uses approximate contact sampling. |
| Agent runtime | Native Rust or WASM CLI with a constrained language and transaction tools | Python scripts, seven MCP tools and progressive docs. GPU previews require an OpenGL context. |

Sculta feature details are documented in its [v0.4.7 language and formats reference](https://github.com/wrong-nebula/sculta/blob/v0.4.7/docs/reference/language-and-formats.md) and [CLI reference](https://github.com/wrong-nebula/sculta/blob/v0.4.7/docs/reference/cli.md).

## 2. Layered System Architecture

```text
┌─────────────────────────────────────────────────────────────────────────┐
│                    AGENT INTERFACES (Token-Optimized)                   │
│  [7-Tool MCP Server]   [CLI: meshwork]    [Python DSL]   [SKILL.md]     │
└──────────────┬──────────────────────────────────────────┬───────────────┘
               ▼                                          ▼
┌──────────────────────────────────────────┐ ┌────────────────────────────┐
│        SEMANTIC SCENE & CONTROL          │ │  VISUAL & SPATIAL STUDIO   │
│ • Scene Graph (Part / Group / Instance)  │ │ • ModernGL GPU PBR Shader  │
│ • Named Sockets & Mating Frames          │ │   (GGX, IBL, PCF Shadows,  │
│ • Constraints (attach, seat_on, align)   │ │    4x MSAA, ACES Filmic)   │
│ • Spatial Auditor (Sampled Contacts,     │ │ • Modes: PBR, Part-ID,      │
│   Floating/Clipping/Manifold/Bounds)     │ │   Wireframe, X-Ray, Slice, │
│ • Session Checkpoints & Undo/Patch       │ │   Targeted Closeup, Minimap│
└──────────────────────┬───────────────────┘ │ • Auto-Annotated Sheets    │
                       ▼                     │ • Embedded GLB + CDN       │
┌──────────────────────────────────────────┐ │   Interactive HTML Viewer  │
│     HYBRID PROCEDURAL GEOMETRY KERNEL    │ └────────────────────────────┘
│ • Math3D: Parallel-Transport Frames      │
│ • Profile2D (Shapely) & Curve3D (Splines)│ ┌────────────────────────────┐
│ • Generators: Extrude, Revolve, Sweep,   │ │   PBR MATERIALS & EXPORT   │
│   Loft, Beveled Solids, String Lattice   │ │ • Vectorized Procedural    │
│ • CSG: C++ Manifold3D (Watertight)       │ │   Textures + Sobel Normals │
│ • Modifiers: Loop Subdivision + Creases,│ │ • Smart Box/Cyl/Triplanar  │
│   3D Noise Displace, Bend/Taper/Twist    │ │   + xatlas UV Unwrapping   │
│ • SDF Smooth-Union / Surface Nets        │ │ • glTF 2.0 / GLB with      │
│ • Terrain: fBm + Hydraulic Erosion +     │ │   shared geometry and PBR  │
│   River/Road Carve + Instanced Scatter   │ │ • OBJ, STL, PLY             │
└──────────────────────────────────────────┘ └────────────────────────────┘
```

## 3. Key Technical Decisions

1. **Rotation-Minimizing Parallel Transport Frames on `Curve3D`**:
   Naive Frenet frames flip 180° at inflection points (ruining S-curved pickaxe handles and closed racket loops). Meshwork computes Bishop / Parallel Transport Frames so every `sweep()` and `loft()` stays twist-free unless explicit `twist_fn` is requested.
2. **Smooth-Group / Crease-Angle Normal Splitting**:
   Hard-surface facets (forged steel bevels, architectural walls) need crisp specular edge highlights while curved surfaces (wooden handles, aerodynamic racket frames) need silky smooth shading. `MeshData.compute_normals(crease_angle=35.0)` splits normals cleanly at sharp angles without duplicating geometry unnecessarily before booleans.
3. **Dual-Layer Verification (Zero-Token-Waste)**:
   - Layer 1 (`audit()`): Float32 topology checks for parts and instance templates, plus sampled spatial contact checks for parts in plain NumPy (`core/topology.py`). `meshwork build --strict` stops before rendering or export when the audit reports warnings or errors.
   - Layer 2 (`render()`): GPU-accelerated ModernGL offscreen PBR studio with annotated contact sheets, Part-ID color coding with legend, targeted close-ups on named parts/sockets, cross-section slices, and top-down minimaps.
4. **Progressive MCP Tool Design**:
   Exposes **7 tools** (`forge`, `scene_run`, `scene_inspect`, `scene_render`, `scene_edit`, `scene_export`, `scene_docs`) so system prompt overhead stays tiny (about 1,000 tokens for all tool schemas) while granting full modeling, editing, inspection, and rendering superpowers.

## 4. Path Tracer (`render/pathtracer.py`)

A two-level BVH is built in NumPy and traced in an OpenGL 4.3 compute shader. Instances share one bottom-level tree, so the 7.1M-triangle stadium fits in 4 GB of video memory.

- **Light:** procedural studios and skies plus emissive triangles, both sampled directly and combined with multiple importance sampling.
- **Surfaces:** GGX with clearcoat, refractive glass, and shading-only rounding on hard edges.
- **Image:** 2x2 supersampling, a variance-guided a-trous denoiser, AgX tone mapping, then downscaling. Averaging after the tone curve keeps bright edges smooth.
- **Stability:** the first sample measures GPU time per tile, and later samples pick a tile size from it. Windows kills any GPU job longer than about two seconds.

Without OpenGL 4.3, `forge` falls back to the raster renderer. `forge --fast` uses it for the review rounds by choice, and still path traces the final `hero.png`.

### Motion and film

`scene/motion.py` holds the maths: a `Mover` is a node with a pivot, a parent, and a list of moves. A bone is a mover without parts, so rigid parts and bending parts share one system. `Scene.pose_matrices` gives one world matrix per mover, the identity at rest, and everything else reads that: `posed()`, the glTF writer, the audit, and the film.

`scene/clearance.py` plays each clip and compares how deep parts cut into each other with how deep they sat at rest. `render/film.py` streams pictures to FFmpeg. The path tracer uploads geometry once. For each picture it rewrites only the instance rows and the small tree above them, and for a bent part its triangles and box sizes. Each light sample gets its own moment within the open shutter, which gives motion blur at no extra cost.

## 5. Forge (`forge.py`, `scene/critique.py`)

`run_forge` is a state machine over plain files. Each call reruns the gates in order and returns the first failure with one next step, so an agent can lose its context and continue from the folder.

Reviews are tied to a hash of geometry, placement, and materials. Changing the model makes the old review stale, and at least two reviewed versions are needed before export. The craft score only finds measurable habits (raw boxes, facets, missing detail, texture scale, coplanar faces that would flicker). It cannot judge likeness, which is why the visual review is mandatory.

## 6. Dependencies and export

The core needs NumPy, Manifold3D, ModernGL, Pillow, Shapely, Earcut, and xatlas. Shapely, Earcut, and xatlas load on first use. `trimesh` and SciPy are only used to read outside files in `meshwork repair` (the `repair` extra), and the MCP SDK is the `mcp` extra.

`simplify_scene` makes the LODs. Texture coordinates and vertex colours travel with the surface as Manifold vertex properties, so printed parts shrink too. `io/collision.py` wraps the parts in convex shapes and joins pairs that fill little empty space. CI runs the official Khronos validator on the exports.

`io/formats.py` writes every format directly. Repeated objects share one mesh in GLB, 3MF, and USDZ. Material colours are sRGB inside Meshwork and are converted to linear light for glTF and USD. STEP output is AP214 with one faceted solid per closed shell, and coplanar triangle pairs merged into quads.
