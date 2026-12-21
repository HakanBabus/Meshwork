# Meshwork Architecture (`ARCHITECTURE.md`)

## 1. Why an Agent-Native 3D Engine?
Traditional 3D suites (Blender, Maya, Houdini) optimize for human eyes, mice, and viewports. Minimalist CAD pipes (OpenSCAD, Sculta) optimize for blocky polyhedral parts. Neither gives AI agents what they actually need to craft **production-grade, richly detailed 3D assets across every domain** (props, weapons, sports equipment, architecture, full maps):

| Capability | Headless Blender (`bpy`) | Sculta (Polyhedral Pipe) | **Meshwork (`meshwork`)** |
| :--- | :--- | :--- | :--- |
| Representation | Fragile imperative UI/BMesh ops | Minimal polyhedral pipe CSG | **Hybrid Kernel**: Curves/Sweeps/Lofts + Manifold3D CSG + Subdiv/Crease + SDF + Terrain |
| Part Placement | Blind `(x,y,z)` math | Manual transforms + edge tags | **Semantic Sockets & Mating Frames** (`attach`, `seat_on`, `align`, `curve_array`) |
| Organic / Curved Detail | Complex BMesh / modifiers | Very limited | **Parallel-Transport Sweeps, Multi-Section Lofts, Catmull-Clark + Creases, Displace, SDF** |
| Environments / Maps | Heavy manual scripting | Not supported | **Eroded Terrain, River/Road Carving, Height/Normal Queries, GPU Instanced Scatter** |
| Materials & UVs | Verbose shader node graphs | Flat solid colors | **Vectorized Procedural PBR Maps (Albedo/Rough/Metal/Normal) + Auto/xatlas UVs** |
| Visual Verification | Slow Cycles/EEVEE setup | Flat CPU shaded 4-view | **<100ms GPU PBR + Shadows + MSAA + Part-ID + Wire + X-Ray + Close-Up + Slice + Minimap** |
| Spatial Control / Audit | None (blind) | Manifold + basic contact | **BVH Contact Graph (`ATTACHED`/`FLOATING`/`OVERLAPPING`) + `measure()` + `query()`** |
| Token Efficiency | Very poor (huge scripts) | Good | **Ultra-Compact API + 6-Tool MCP + Progressive Docs + Incremental Session Patching** |
| Human Inspection | Heavy 1GB app | Web-only | **Built-in Single-File Interactive Three.js Studio Viewer** |

## 2. Layered System Architecture

```text
┌─────────────────────────────────────────────────────────────────────────┐
│                    AGENT INTERFACES (Token-Optimized)                   │
│  [6-Tool MCP Server]   [CLI: meshwork]    [Python DSL]   [SKILL.md]     │
└──────────────┬──────────────────────────────────────────┬───────────────┘
               ▼                                          ▼
┌──────────────────────────────────────────┐ ┌────────────────────────────┐
│        SEMANTIC SCENE & CONTROL          │ │  VISUAL & SPATIAL STUDIO   │
│ • Scene Graph (Part / Group / Instance)  │ │ • ModernGL GPU PBR Shader  │
│ • Named Sockets & Mating Frames          │ │   (GGX, IBL, PCF Shadows,  │
│ • Constraints (attach, seat_on, align)   │ │    4x MSAA, ACES Filmic)   │
│ • Spatial Auditor (BVH Contact Graph,    │ │ • Modes: PBR, Part-ID,     │
│   Floating/Clipping/Manifold/Bounds)     │ │   Wireframe, X-Ray, Slice, │
│ • Session Checkpoints & Undo/Patch       │ │   Targeted Closeup, Minimap│
└──────────────────────┬───────────────────┘ │ • Auto-Annotated Sheets    │
                       ▼                     │ • Software Fallback +      │
┌──────────────────────────────────────────┐ │   Interactive HTML Viewer  │
│     HYBRID PROCEDURAL GEOMETRY KERNEL    │ └────────────────────────────┘
│ • Math3D: Parallel-Transport Frames      │
│ • Profile2D (Shapely) & Curve3D (Splines)│ ┌────────────────────────────┐
│ • Generators: Extrude, Revolve, Sweep,   │ │   PBR MATERIALS & EXPORT   │
│   Loft, Beveled Solids, String Lattice   │ │ • Vectorized Procedural    │
│ • CSG: C++ Manifold3D (Watertight)       │ │   Textures + Sobel Normals │
│ • Modifiers: Catmull-Clark+Crease, Bevel,│ │ • Smart Box/Cyl/Triplanar  │
│   3D Noise Displace, Bend/Taper/Twist    │ │   + xatlas UV Unwrapping   │
│ • SDF Smooth-Union / Marching Cubes      │ │ • glTF 2.0 / GLB (Instanced│
│ • Terrain: fBm + Hydraulic Erosion +     │ │   + Embedded PBR Maps),    │
│   River/Road Carve + Instanced Scatter   │ │   OBJ, STL, PLY            │
└──────────────────────────────────────────┘ └────────────────────────────┘
```

## 3. Key Technical Decisions

1. **Rotation-Minimizing Parallel Transport Frames on `Curve3D`**:
   Naive Frenet frames flip 180° at inflection points (ruining S-curved pickaxe handles and closed racket loops). Meshwork computes Bishop / Parallel Transport Frames so every `sweep()` and `loft()` stays twist-free unless explicit `twist_fn` is requested.
2. **Smooth-Group / Crease-Angle Normal Splitting**:
   Hard-surface facets (forged steel bevels, architectural walls) need crisp specular edge highlights while curved surfaces (wooden handles, aerodynamic racket frames) need silky smooth shading. `MeshData.compute_normals(crease_angle=35.0)` splits normals cleanly at sharp angles without duplicating geometry unnecessarily before booleans.
3. **Dual-Layer Verification (Zero-Token-Waste)**:
   - Layer 1 (`audit()`): Pure math via scipy KDTree / trimesh proximity + Manifold topology checks. Runs in ~20-100ms, outputs ~150 tokens. Catches floating parts, accidental interpenetration, inverted normals, scale errors, and degenerate meshes BEFORE rendering.
   - Layer 2 (`render()`): GPU-accelerated ModernGL offscreen PBR studio with annotated contact sheets, Part-ID color coding with legend, targeted close-ups on named parts/sockets, cross-section slices, and top-down minimaps.
4. **Progressive MCP Tool Design**:
   Exposes exactly **6 tools** (`scene_run`, `scene_inspect`, `scene_render`, `scene_edit`, `scene_export`, `scene_docs`) so system prompt overhead stays tiny (~600 tokens total for all tool schemas) while granting full modeling, editing, inspection, and rendering superpowers.
