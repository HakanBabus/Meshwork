"""Headless ModernGL GPU PBR Renderer: Hardware Instancing, HDR + Optical Bloom, 2048px PCF Shadows, 4 Lighting Presets, Visibility Layers."""

from __future__ import annotations

import colorsys
from dataclasses import dataclass
from typing import Any, Sequence

import moderngl
import numpy as np
from PIL import Image

from ..core.math3d import (
    Vec3Like,
    as_vec3,
    mat4_look_at,
    mat4_ortho,
    mat4_perspective,
    normalize,
)
from ..core.mesh import MeshData
from ..materials.pbr import Material
from ..materials.procedural import warm_textures
from ..scene.scene import Scene
from .context import get_context

# ---------------------------------------------------------------------------
# Lighting & Environment Presets
# ---------------------------------------------------------------------------

LIGHTING_PRESETS: dict[str, dict[str, Any]] = {
    "studio": {
        "sky_top": (0.13, 0.16, 0.21),
        "sky_mid": (0.21, 0.25, 0.31),
        "sky_bot": (0.16, 0.18, 0.22),
        "key_dir": (0.62, 0.92, 0.54),
        "key_color": (2.85, 2.75, 2.58),
        "fill_dir": (-0.75, 0.45, 0.42),
        "fill_color": (0.88, 1.02, 1.24),
        "rim_dir": (-0.30, 0.55, -0.82),
        "rim_color": (1.10, 0.96, 0.84),
        "ambient_sky": (0.42, 0.47, 0.56),
        "ambient_gnd": (0.14, 0.13, 0.12),
        "exposure": 1.06,
        "bloom": 0.22,
    },
    "daylight": {
        "sky_top": (0.16, 0.38, 0.72),
        "sky_mid": (0.48, 0.68, 0.88),
        "sky_bot": (0.64, 0.74, 0.82),
        "key_dir": (0.58, 0.82, 0.45),
        "key_color": (3.25, 3.05, 2.72),
        "fill_dir": (-0.65, 0.55, -0.35),
        "fill_color": (0.78, 0.98, 1.32),
        "rim_dir": (-0.25, 0.42, -0.85),
        "rim_color": (0.72, 0.82, 0.96),
        "ambient_sky": (0.52, 0.66, 0.86),
        "ambient_gnd": (0.22, 0.24, 0.20),
        "exposure": 1.02,
        "bloom": 0.18,
    },
    "golden_hour": {
        "sky_top": (0.11, 0.19, 0.38),
        "sky_mid": (0.52, 0.36, 0.36),
        "sky_bot": (0.88, 0.54, 0.32),
        "key_dir": (0.82, 0.42, 0.38),
        "key_color": (3.40, 2.25, 1.48),
        "fill_dir": (-0.65, 0.65, -0.40),
        "fill_color": (0.68, 0.86, 1.35),
        "rim_dir": (-0.45, 0.55, -0.75),
        "rim_color": (1.45, 0.96, 0.62),
        "ambient_sky": (0.44, 0.46, 0.62),
        "ambient_gnd": (0.20, 0.15, 0.12),
        "exposure": 1.06,
        "bloom": 0.32,
    },
    "night_stadium": {
        "sky_top": (0.02, 0.04, 0.09),
        "sky_mid": (0.05, 0.08, 0.16),
        "sky_bot": (0.08, 0.11, 0.19),
        "key_dir": (0.35, 0.96, 0.32),
        "key_color": (2.95, 3.05, 3.25),
        "fill_dir": (-0.45, 0.90, -0.35),
        "fill_color": (1.55, 1.65, 1.85),
        "rim_dir": (0.10, 0.78, -0.62),
        "rim_color": (1.25, 1.35, 1.55),
        "ambient_sky": (0.26, 0.32, 0.45),
        "ambient_gnd": (0.11, 0.14, 0.12),
        "exposure": 1.12,
        "bloom": 0.44,
    },
}

# Photo-only environments get the closest raster preview.
LIGHTING_PRESETS["studio_white"] = {**LIGHTING_PRESETS["studio"], "sky_top": (0.80, 0.81, 0.83), "sky_mid": (0.90, 0.90, 0.91), "sky_bot": (0.86, 0.86, 0.87)}
LIGHTING_PRESETS["studio_dark"] = {**LIGHTING_PRESETS["studio"], "sky_top": (0.03, 0.03, 0.04), "sky_mid": (0.07, 0.08, 0.09), "sky_bot": (0.05, 0.05, 0.06)}
LIGHTING_PRESETS["evening"] = {**LIGHTING_PRESETS["studio_dark"], "key_color": (1.7, 1.45, 1.15), "bloom": 0.36}
LIGHTING_PRESETS["overcast"] = {**LIGHTING_PRESETS["daylight"], "sky_top": (0.62, 0.66, 0.70), "sky_mid": (0.76, 0.78, 0.80), "key_color": (1.7, 1.7, 1.7)}

# ---------------------------------------------------------------------------
# GLSL 330 Shaders (Hardware-Instanced Shadow + PBR + HDR Bloom Post-Process)
# ---------------------------------------------------------------------------

_SHADOW_VERT = """
#version 330 core
in vec3 in_position;
in vec4 in_inst_c0;
in vec4 in_inst_c1;
in vec4 in_inst_c2;
in vec4 in_inst_c3;
uniform mat4 u_light_vp;
void main() {
    mat4 model = mat4(in_inst_c0, in_inst_c1, in_inst_c2, in_inst_c3);
    gl_Position = u_light_vp * model * vec4(in_position, 1.0);
}
"""

_SHADOW_FRAG = """
#version 330 core
void main() {}
"""

_BG_VERT = """
#version 330 core
const vec2 POS[3] = vec2[](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
out vec2 v_uv;
void main() {
    vec2 p = POS[gl_VertexID];
    v_uv = p * 0.5 + 0.5;
    gl_Position = vec4(p, 0.9999, 1.0);
}
"""

_BG_FRAG = """
#version 330 core
in vec2 v_uv;
out vec4 fragColor;
uniform vec3 u_top_color;
uniform vec3 u_mid_color;
uniform vec3 u_bot_color;
void main() {
    float t = clamp(v_uv.y, 0.0, 1.0);
    vec3 col = (t < 0.45)
        ? mix(u_bot_color, u_mid_color, smoothstep(0.0, 0.45, t))
        : mix(u_mid_color, u_top_color, smoothstep(0.45, 1.0, t));
    vec2 d = v_uv - vec2(0.5);
    col *= (1.0 - 0.14 * dot(d, d));
    fragColor = vec4(col, 1.0);
}
"""

_GROUND_VERT = """
#version 330 core
in vec3 in_position;
uniform mat4 u_vp;
uniform mat4 u_light_vp;
out vec3 v_world_pos;
out vec4 v_light_pos;
void main() {
    v_world_pos = in_position;
    v_light_pos = u_light_vp * vec4(in_position, 1.0);
    gl_Position = u_vp * vec4(in_position, 1.0);
}
"""

_GROUND_FRAG = """
#version 330 core
in vec3 v_world_pos;
in vec4 v_light_pos;
out vec4 fragColor;

uniform vec3 u_center;
uniform float u_radius;
uniform float u_grid_step;
uniform vec3 u_bg_color;
uniform sampler2D u_shadow_map;
uniform int u_use_shadows;

float sampleShadow(vec4 lp) {
    if (u_use_shadows == 0) return 1.0;
    vec3 proj = lp.xyz / lp.w * 0.5 + 0.5;
    if (proj.x < 0.0 || proj.x > 1.0 || proj.y < 0.0 || proj.y > 1.0 || proj.z > 1.0) return 1.0;
    float bias = 0.0020;
    vec2 texel = 1.0 / vec2(textureSize(u_shadow_map, 0));
    float vis = 0.0;
    for (int x = -1; x <= 1; ++x) {
        for (int y = -1; y <= 1; ++y) {
            float d = texture(u_shadow_map, proj.xy + vec2(x, y) * texel * 1.4).r;
            vis += (proj.z - bias <= d) ? 1.0 : 0.0;
        }
    }
    return vis / 9.0;
}

void main() {
    float dist = length(v_world_pos.xz - u_center.xz);
    float fade = 1.0 - smoothstep(u_radius * 0.55, u_radius * 1.55, dist);
    if (fade <= 0.002) discard;

    vec2 coord = v_world_pos.xz / max(u_grid_step, 0.001);
    vec2 grid = abs(fract(coord - 0.5) - 0.5) / max(fwidth(coord), vec2(0.0005));
    float line = 1.0 - min(min(grid.x, grid.y), 1.0);

    vec2 major_coord = v_world_pos.xz / max(u_grid_step * 5.0, 0.005);
    vec2 mgrid = abs(fract(major_coord - 0.5) - 0.5) / max(fwidth(major_coord), vec2(0.0005));
    float mline = 1.0 - min(min(mgrid.x, mgrid.y), 1.0);

    float shadow = sampleShadow(v_light_pos);
    float shadow_dark = (1.0 - shadow) * 0.42;

    vec3 col = u_bg_color * (1.0 - shadow_dark);
    col = mix(col, vec3(0.46, 0.53, 0.64), line * 0.24);
    col = mix(col, vec3(0.62, 0.72, 0.85), mline * 0.40);

    float ax_x = 1.0 - smoothstep(0.0, max(fwidth(v_world_pos.z) * 1.6, 0.002), abs(v_world_pos.z));
    float ax_z = 1.0 - smoothstep(0.0, max(fwidth(v_world_pos.x) * 1.6, 0.002), abs(v_world_pos.x));
    col = mix(col, vec3(0.85, 0.28, 0.28), ax_x * 0.45);
    col = mix(col, vec3(0.28, 0.54, 0.90), ax_z * 0.45);

    float alpha = clamp((shadow_dark + line * 0.28 + mline * 0.45 + (ax_x + ax_z) * 0.35 + 0.10) * fade, 0.0, 0.92);
    fragColor = vec4(col, alpha);
}
"""

_PBR_VERT = """
#version 330 core
in vec3 in_position;
in vec3 in_normal;
in vec2 in_uv;
in vec4 in_vcolor;

// Hardware-instanced per-instance transform (4 columns) + per-instance RGBA color tint!
in vec4 in_inst_c0;
in vec4 in_inst_c1;
in vec4 in_inst_c2;
in vec4 in_inst_c3;
in vec4 in_inst_color;

uniform mat4 u_vp;
uniform mat4 u_light_vp;

out vec3 v_world_pos;
out vec3 v_normal;
out vec2 v_uv;
out vec4 v_vcolor;
out vec4 v_inst_color;
out vec4 v_light_pos;

void main() {
    mat4 model = mat4(in_inst_c0, in_inst_c1, in_inst_c2, in_inst_c3);
    vec4 wp = model * vec4(in_position, 1.0);
    v_world_pos = wp.xyz;
    mat3 nmat = transpose(inverse(mat3(model)));
    v_normal = normalize(nmat * in_normal);
    v_uv = in_uv;
    v_vcolor = in_vcolor;
    v_inst_color = in_inst_color;
    v_light_pos = u_light_vp * wp;
    gl_Position = u_vp * wp;
}
"""

_PBR_FRAG = """
#version 330 core
in vec3 v_world_pos;
in vec3 v_normal;
in vec2 v_uv;
in vec4 v_vcolor;
in vec4 v_inst_color;
in vec4 v_light_pos;

out vec4 fragColor;

uniform vec3 u_cam_pos;
uniform int u_mode; // 0=pbr(HDR linear), 1=part_id, 2=clay, 3=wire_overlay, 4=xray
uniform vec4 u_base_color;
uniform float u_metallic;
uniform float u_roughness;
uniform vec3 u_emissive;
uniform int u_use_vcolor;
uniform int u_use_tex;
uniform vec2 u_uv_tiling;
uniform float u_normal_strength;
uniform vec3 u_part_color;
uniform int u_use_shadows;

uniform int u_clip_enabled;
uniform vec3 u_clip_normal;
uniform float u_clip_offset;

uniform vec3 u_key_dir;
uniform vec3 u_key_color;
uniform vec3 u_fill_dir;
uniform vec3 u_fill_color;
uniform vec3 u_rim_dir;
uniform vec3 u_rim_color;
uniform vec3 u_ambient_sky;
uniform vec3 u_ambient_gnd;

uniform sampler2D u_albedo_tex;
uniform sampler2D u_mr_tex;
uniform sampler2D u_normal_tex;
uniform sampler2D u_shadow_map;

const float PI = 3.14159265359;

vec3 srgbToLinear(vec3 c) { return pow(max(c, vec3(0.0)), vec3(2.2)); }

vec3 perturbNormal(vec3 N, vec3 pos, vec2 uv, vec3 mapN) {
    vec3 dp1 = dFdx(pos);
    vec3 dp2 = dFdy(pos);
    vec2 duv1 = dFdx(uv);
    vec2 duv2 = dFdy(uv);
    vec3 dp2perp = cross(dp2, N);
    vec3 dp1perp = cross(N, dp1);
    vec3 T = dp2perp * duv1.x + dp1perp * duv2.x;
    vec3 B = dp2perp * duv1.y + dp1perp * duv2.y;
    float invmax = inversesqrt(max(dot(T, T), dot(B, B)) + 1e-8);
    mat3 TBN = mat3(T * invmax, B * invmax, N);
    return normalize(TBN * mapN);
}

float distributionGGX(vec3 N, vec3 H, float rough) {
    float a = rough * rough;
    float a2 = a * a;
    float NdotH = max(dot(N, H), 0.0);
    float denom = NdotH * NdotH * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 1e-5);
}

float geomSchlickGGX(float NdotV, float rough) {
    float r = rough + 1.0;
    float k = (r * r) / 8.0;
    return NdotV / max(NdotV * (1.0 - k) + k, 1e-5);
}

float geomSmith(vec3 N, vec3 V, vec3 L, float rough) {
    return geomSchlickGGX(max(dot(N, V), 0.0), rough) * geomSchlickGGX(max(dot(N, L), 0.0), rough);
}

vec3 fresnelSchlick(float cosTheta, vec3 F0) {
    return F0 + (1.0 - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

vec3 studioEnv(vec3 R, float rough) {
    float y = clamp(R.y, -1.0, 1.0);
    vec3 sky = mix(u_ambient_gnd, u_ambient_sky * 1.45, smoothstep(-0.15, 0.85, y));
    float sb1 = smoothstep(0.62 - rough * 0.4, 0.96, R.y);
    float sb2 = smoothstep(0.55 - rough * 0.35, 0.92, dot(normalize(R), normalize(u_key_dir)));
    float sb3 = smoothstep(0.55 - rough * 0.35, 0.92, dot(normalize(R), normalize(u_rim_dir)));
    vec3 boxes = vec3(1.10, 1.15, 1.25) * sb1 * (1.0 - rough * 0.55)
               + normalize(u_key_color + vec3(0.01)) * sb2 * (1.0 - rough * 0.6) * 0.95
               + normalize(u_fill_color + vec3(0.01)) * sb3 * (1.0 - rough * 0.6) * 0.65;
    return sky + boxes;
}

float sampleShadow(vec4 lp, vec3 N, vec3 L) {
    if (u_use_shadows == 0) return 1.0;
    vec3 proj = lp.xyz / lp.w * 0.5 + 0.5;
    if (proj.x < 0.0 || proj.x > 1.0 || proj.y < 0.0 || proj.y > 1.0 || proj.z > 1.0) return 1.0;
    float bias = max(0.0024 * (1.0 - max(dot(N, L), 0.0)), 0.00055);
    vec2 texel = 1.0 / vec2(textureSize(u_shadow_map, 0));
    float vis = 0.0;
    for (int x = -1; x <= 1; ++x) {
        for (int y = -1; y <= 1; ++y) {
            float d = texture(u_shadow_map, proj.xy + vec2(x, y) * texel * 1.25).r;
            vis += (proj.z - bias <= d) ? 1.0 : 0.0;
        }
    }
    return vis / 9.0;
}

vec3 evalDirLight(vec3 N, vec3 V, vec3 L, vec3 radiance, vec3 albedo, float metallic, float rough, vec3 F0) {
    vec3 H = normalize(V + L);
    float NdotL = max(dot(N, L), 0.0);
    if (NdotL <= 0.0) return vec3(0.0);
    float NDF = distributionGGX(N, H, rough);
    float G = geomSmith(N, V, L, rough);
    vec3 F = fresnelSchlick(max(dot(H, V), 0.0), F0);
    vec3 spec = (NDF * G * F) / max(4.0 * max(dot(N, V), 0.0) * NdotL + 1e-4, 1e-4);
    vec3 kD = (vec3(1.0) - F) * (1.0 - metallic);
    return (kD * albedo / PI + spec) * radiance * NdotL;
}

void main() {
    if (u_clip_enabled == 1) {
        if (dot(v_world_pos, u_clip_normal) > u_clip_offset) discard;
    }

    vec3 N = normalize(v_normal);
    if (!gl_FrontFacing) N = -N;
    vec3 V = normalize(u_cam_pos - v_world_pos);

    if (u_mode == 3) {
        fragColor = vec4(0.08, 0.11, 0.16, 0.72);
        return;
    }
    if (u_mode == 4) {
        float fres = pow(1.0 - abs(dot(N, V)), 1.9);
        vec3 col = mix(u_part_color * 0.55 + vec3(0.10, 0.22, 0.35), vec3(0.65, 0.92, 1.0), fres);
        fragColor = vec4(col, clamp(0.16 + 0.68 * fres, 0.14, 0.84));
        return;
    }
    if (u_clip_enabled == 1 && !gl_FrontFacing) {
        vec3 cut_col = mix(vec3(0.92, 0.34, 0.18), u_part_color, 0.35);
        float shade = 0.55 + 0.45 * max(dot(N, normalize(u_key_dir)), 0.0);
        fragColor = vec4(srgbToLinear(cut_col * shade), 1.0);
        return;
    }
    if (u_mode == 1) {
        float l1 = max(dot(N, normalize(u_key_dir)), 0.0);
        float l2 = max(dot(N, normalize(u_fill_dir)), 0.0);
        float rim = pow(1.0 - max(dot(N, V), 0.0), 2.5) * 0.22;
        vec3 c = u_part_color * (0.44 + 0.50 * l1 + 0.20 * l2) + vec3(rim);
        fragColor = vec4(clamp(c, 0.0, 1.0), 1.0);
        return;
    }
    if (u_mode == 2) {
        vec3 clay = vec3(0.76, 0.78, 0.81);
        float l1 = max(dot(N, normalize(u_key_dir)), 0.0);
        float l2 = max(dot(N, normalize(u_fill_dir)), 0.0);
        float hemi = 0.5 * N.y + 0.5;
        vec3 c = clay * (0.28 + 0.14 * hemi + 0.58 * l1 + 0.22 * l2);
        fragColor = vec4(clamp(c, 0.0, 1.0), 1.0);
        return;
    }

    // Full HDR Cook-Torrance PBR (outputs linear HDR radiance for optical bloom + ACES tone map!)
    vec2 uv = v_uv * u_uv_tiling;
    vec3 albedo_srgb = u_base_color.rgb * v_inst_color.rgb;
    float alpha = u_base_color.a * v_inst_color.a;
    float metallic = u_metallic;
    float rough = clamp(u_roughness, 0.05, 1.0);

    if (u_use_tex == 1) {
        albedo_srgb *= texture(u_albedo_tex, uv).rgb;
        vec3 mr = texture(u_mr_tex, uv).rgb;
        rough = clamp(mr.g, 0.05, 1.0);
        metallic = clamp(mr.b, 0.0, 1.0);
        vec3 mapN = texture(u_normal_tex, uv).rgb * 2.0 - 1.0;
        mapN.xy *= u_normal_strength;
        N = perturbNormal(N, v_world_pos, uv, normalize(mapN));
    }

    if (u_use_vcolor == 1) {
        albedo_srgb *= v_vcolor.rgb;
    }

    vec3 albedo = srgbToLinear(albedo_srgb);
    vec3 F0 = mix(vec3(0.04), albedo, metallic);

    float sh = sampleShadow(v_light_pos, N, normalize(u_key_dir));
    vec3 Lo = vec3(0.0);
    Lo += evalDirLight(N, V, normalize(u_key_dir), u_key_color, albedo, metallic, rough, F0) * (0.18 + 0.82 * sh);
    Lo += evalDirLight(N, V, normalize(u_fill_dir), u_fill_color, albedo, metallic, rough, F0);
    Lo += evalDirLight(N, V, normalize(u_rim_dir), u_rim_color, albedo, metallic, rough, F0);

    vec3 F_ibl = fresnelSchlick(max(dot(N, V), 0.0), F0);
    vec3 kD_ibl = (vec3(1.0) - F_ibl) * (1.0 - metallic);
    // Subtle cavity darkening using vertical hemisphere factor
    float cavity = 0.72 + 0.28 * (0.5 * N.y + 0.5);
    vec3 diff_env = mix(u_ambient_gnd, u_ambient_sky, 0.5 * N.y + 0.5) * cavity;
    vec3 R = reflect(-V, N);
    vec3 spec_env = studioEnv(R, rough) * (1.0 - rough * 0.70);
    vec3 ambient = kD_ibl * albedo * diff_env * 0.82 + F_ibl * spec_env * (0.45 + 0.55 * sh);

    // Emissive radiance > 1.0 naturally triggers optical bloom!
    vec3 em_lin = pow(max(u_emissive, vec3(0.0)), vec3(1.8)) * 2.6;
    // Allow textured emissive screens (like Jumbotrons / LED ad boards) to glow with their texture color!
    if (length(u_emissive) > 0.01 && u_use_tex == 1) {
        em_lin *= albedo * 2.2;
    }

    vec3 hdr_color = ambient + Lo + em_lin;
    fragColor = vec4(hdr_color, alpha);
}
"""

_BLOOM_EXTRACT_FRAG = """
#version 330 core
in vec2 v_uv;
out vec4 fragColor;
uniform sampler2D u_hdr;
uniform float u_threshold;
void main() {
    vec3 c = texture(u_hdr, v_uv).rgb;
    float lum = dot(c, vec3(0.2126, 0.7152, 0.0722));
    float soft = clamp((lum - u_threshold) / max(lum, 0.001), 0.0, 1.0);
    fragColor = vec4(c * soft, 1.0);
}
"""

_BLUR_FRAG = """
#version 330 core
in vec2 v_uv;
out vec4 fragColor;
uniform sampler2D u_tex;
uniform vec2 u_dir;
const float W[5] = float[](0.227027, 0.1945946, 0.1216216, 0.054054, 0.016216);
void main() {
    vec2 texel = u_dir / vec2(textureSize(u_tex, 0));
    vec3 res = texture(u_tex, v_uv).rgb * W[0];
    for (int i = 1; i < 5; ++i) {
        res += texture(u_tex, v_uv + texel * float(i) * 1.4).rgb * W[i];
        res += texture(u_tex, v_uv - texel * float(i) * 1.4).rgb * W[i];
    }
    fragColor = vec4(res, 1.0);
}
"""

_TONEMAP_FRAG = """
#version 330 core
in vec2 v_uv;
out vec4 fragColor;
uniform sampler2D u_hdr;
uniform sampler2D u_bloom;
uniform float u_exposure;
uniform float u_bloom_strength;
uniform int u_is_hdr;

vec3 acesToneMap(vec3 x) {
    const float a = 2.51, b = 0.03, c = 2.43, d = 0.59, e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

void main() {
    vec3 col = texture(u_hdr, v_uv).rgb;
    if (u_is_hdr == 1) {
        col += texture(u_bloom, v_uv).rgb * u_bloom_strength;
        col = acesToneMap(col * u_exposure);
        col = pow(max(col, vec3(0.0)), vec3(1.0 / 2.2));
    }
    fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
"""


def part_id_palette(index: int) -> tuple[float, float, float]:
    h = (index * 0.61803398875 + 0.07) % 1.0
    s = 0.72 if (index % 2 == 0) else 0.58
    v = 0.88 if (index % 3 != 2) else 0.74
    return colorsys.hsv_to_rgb(h, s, v)


@dataclass
class _GPUMeshBatch:
    name: str
    part_color: tuple[float, float, float]
    material: Material
    vbo: Any
    ibo: Any
    inst_vbo: Any
    vao_pbr: Any
    vao_shadow: Any
    instance_count: int
    has_vcolor: bool
    is_transparent: bool
    textures: tuple[Any, Any, Any] | None


class HeadlessGPURenderer:
    """Singleton-backed ModernGL renderer with Hardware Instancing, HDR Bloom, 2048px Shadows, and 4 Sky Presets."""

    _shared_ctx: moderngl.Context | None = None

    def __init__(self) -> None:
        if HeadlessGPURenderer._shared_ctx is None:
            HeadlessGPURenderer._shared_ctx = get_context()
        self.ctx = HeadlessGPURenderer._shared_ctx
        self.prog_shadow = self.ctx.program(vertex_shader=_SHADOW_VERT, fragment_shader=_SHADOW_FRAG)
        self.prog_bg = self.ctx.program(vertex_shader=_BG_VERT, fragment_shader=_BG_FRAG)
        self.prog_ground = self.ctx.program(vertex_shader=_GROUND_VERT, fragment_shader=_GROUND_FRAG)
        self.prog_pbr = self.ctx.program(vertex_shader=_PBR_VERT, fragment_shader=_PBR_FRAG)
        self.prog_bloom_ext = self.ctx.program(vertex_shader=_BG_VERT, fragment_shader=_BLOOM_EXTRACT_FRAG)
        self.prog_blur = self.ctx.program(vertex_shader=_BG_VERT, fragment_shader=_BLUR_FRAG)
        self.prog_tonemap = self.ctx.program(vertex_shader=_BG_VERT, fragment_shader=_TONEMAP_FRAG)

        self.vao_bg = self.ctx.vertex_array(self.prog_bg, [])
        self.vao_bloom_ext = self.ctx.vertex_array(self.prog_bloom_ext, [])
        self.vao_blur = self.ctx.vertex_array(self.prog_blur, [])
        self.vao_tonemap = self.ctx.vertex_array(self.prog_tonemap, [])
        # Retain all three source maps until their GPU textures are released.
        self._tex_cache: dict[tuple[int, ...], tuple[tuple[np.ndarray, ...], tuple[Any, Any, Any]]] = {}

    def _get_or_upload_textures(self, mat: Material) -> tuple[Any, Any, Any] | None:
        arrs = mat.get_texture_arrays()
        if arrs is None:
            return None
        key = tuple(id(array) for array in arrs)
        if key in self._tex_cache:
            return self._tex_cache[key][1]
        albedo, mr, normal = arrs
        h, w, _ = albedo.shape
        # Flip image rows vertically on OpenGL upload so v=0 is bottom-left & v=1 is top-right —
        # achieving 100% EXACT UV parity with Blender and trimesh's glTF 2.0 (.glb) exporter!
        t_alb = self.ctx.texture((w, h), 3, np.ascontiguousarray(albedo[::-1]).tobytes())
        t_mr = self.ctx.texture((w, h), 3, np.ascontiguousarray(mr[::-1]).tobytes())
        t_nor = self.ctx.texture((w, h), 3, np.ascontiguousarray(normal[::-1]).tobytes())
        for t in (t_alb, t_mr, t_nor):
            t.build_mipmaps()
            t.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
            t.repeat_x = True
            t.repeat_y = True
            t.anisotropy = 8.0
        textures = (t_alb, t_mr, t_nor)
        self._tex_cache[key] = (arrs, textures)
        return textures

    def _release_textures(self) -> None:
        for _, textures in self._tex_cache.values():
            for texture in textures:
                texture.release()
        self._tex_cache.clear()

    def _upload_mesh_batch(
        self,
        name: str,
        mesh: MeshData,
        material: Material,
        transforms: Sequence[np.ndarray],
        color_index: int,
        instance_colors: Sequence[tuple[float, float, float, float]] | None = None,
    ) -> _GPUMeshBatch | None:
        verts, faces, normals, uvs, vcols = mesh.prepare_for_render()
        if len(faces) == 0 or len(transforms) == 0:
            return None
        if vcols is None:
            vc = np.ones((len(verts), 4), dtype=np.float32)
            has_vc = False
        else:
            vc = vcols.astype(np.float32)
            has_vc = True

        n_inst = len(transforms)
        # Pack per-instance data: 4 columns of model matrix (column-major = mat.T rows!) + RGBA tint (20 floats / instance)
        mats = np.asarray(transforms, dtype=np.float32)  # (N, 4, 4)
        mats_col_major = np.transpose(mats, (0, 2, 1)).reshape(n_inst, 16)
        if instance_colors is not None and len(instance_colors) == n_inst:
            icols = np.asarray(instance_colors, dtype=np.float32).reshape(n_inst, 4)
        else:
            icols = np.ones((n_inst, 4), dtype=np.float32)
        inst_data = np.hstack([mats_col_major, icols]).astype(np.float32)

        interleaved = np.hstack([verts, normals, uvs, vc]).astype(np.float32)
        vbo = self.ctx.buffer(np.ascontiguousarray(interleaved).tobytes())
        ibo = self.ctx.buffer(np.ascontiguousarray(faces, dtype=np.uint32).tobytes())
        inst_vbo = self.ctx.buffer(np.ascontiguousarray(inst_data).tobytes())

        vao_pbr = self.ctx.vertex_array(
            self.prog_pbr,
            [
                (vbo, "3f 3f 2f 4f", "in_position", "in_normal", "in_uv", "in_vcolor"),
                (inst_vbo, "4f 4f 4f 4f 4f /i", "in_inst_c0", "in_inst_c1", "in_inst_c2", "in_inst_c3", "in_inst_color"),
            ],
            index_buffer=ibo,
        )
        vao_shadow = self.ctx.vertex_array(
            self.prog_shadow,
            [
                (vbo, "3f 36x", "in_position"),
                (inst_vbo, "4f 4f 4f 4f 16x /i", "in_inst_c0", "in_inst_c1", "in_inst_c2", "in_inst_c3"),
            ],
            index_buffer=ibo,
        )
        textures = self._get_or_upload_textures(material)
        is_transp = (material.alpha_mode == "BLEND") or (material.base_color[3] < 0.99)
        return _GPUMeshBatch(
            name=name,
            part_color=part_id_palette(color_index),
            material=material,
            vbo=vbo,
            ibo=ibo,
            inst_vbo=inst_vbo,
            vao_pbr=vao_pbr,
            vao_shadow=vao_shadow,
            instance_count=n_inst,
            has_vcolor=has_vc,
            is_transparent=is_transp,
            textures=textures,
        )

    def _prepare_scene_batches(
        self,
        scene: Scene,
        hide: Sequence[str] | None = None,
        solo: Sequence[str] | None = None,
    ) -> tuple[list[_GPUMeshBatch], list[tuple[str, tuple[float, float, float], int]]]:
        hide_p, hide_i = scene.match_names(hide) if hide else ([], [])
        hide_p_set, hide_i_set = set(hide_p), set(hide_i)
        if solo:
            solo_p, solo_i = scene.match_names(solo)
            solo_p_set, solo_i_set = set(solo_p), set(solo_i)
        else:
            solo_p_set = solo_i_set = None

        batches: list[_GPUMeshBatch] = []
        legend: list[tuple[str, tuple[float, float, float], int]] = []
        c_idx = 0
        for name, part in scene.parts.items():
            if name in hide_p_set:
                continue
            if solo_p_set is not None and name not in solo_p_set:
                continue
            b = self._upload_mesh_batch(name, part.mesh, part.material, [part.transform], c_idx)
            if b is not None:
                batches.append(b)
                legend.append((name, b.part_color, part.mesh.triangle_count))
                c_idx += 1
        for grp in scene.instances.values():
            if grp.name in hide_i_set or not grp.transforms:
                continue
            if solo_i_set is not None and grp.name not in solo_i_set:
                continue
            grp_col = part_id_palette(c_idx)
            for pc in grp.pieces:
                b = self._upload_mesh_batch(
                    f"{grp.name}:{pc.suffix}",
                    pc.mesh,
                    pc.material,
                    grp.transforms,
                    c_idx,
                    instance_colors=grp.colors,
                )
                if b is not None:
                    b.part_color = grp_col
                    batches.append(b)
            legend.append((f"[INST] {grp.name} x{grp.instance_count}", grp_col, grp.total_triangles))
            c_idx += 1
        return batches, legend

    def _release_batches(self, batches: list[_GPUMeshBatch]) -> None:
        for b in batches:
            b.vao_pbr.release()
            b.vao_shadow.release()
            b.vbo.release()
            b.ibo.release()
            b.inst_vbo.release()

    def render_views(
        self,
        scene: Scene,
        views: list[dict[str, Any]],
        width: int = 720,
        height: int = 540,
        mode: str = "pbr",
        lighting: str = "studio",
        show_ground: bool = True,
        clip_plane: tuple[Vec3Like, float] | None = None,
        shadows: bool = True,
        hide: Sequence[str] | None = None,
        solo: Sequence[str] | None = None,
    ) -> tuple[list[Image.Image], list[tuple[str, tuple[float, float, float], int]]]:
        """Hardware-instanced HDR PBR + Optical Bloom multi-view render pass."""
        self._release_textures()
        for name in (lighting, *(str(v["lighting"]) for v in views if v.get("lighting"))):
            if name not in LIGHTING_PRESETS:
                raise ValueError(f"Unknown lighting '{name}'. Use one of: {', '.join(LIGHTING_PRESETS)}")
        preset = LIGHTING_PRESETS[lighting]
        warm_textures(scene.materials())
        batches, legend = self._prepare_scene_batches(scene, hide=hide, solo=solo)

        bmin, bmax = scene.bounds()
        s_center = (bmin + bmax) * 0.5
        s_size = bmax - bmin
        s_radius = max(float(np.linalg.norm(s_size)) * 0.5, 0.05)

        # 2048x2048 Hardware-Instanced Shadow Map (rendered ONCE for all views!)
        shadow_size = 2048
        shadow_tex = self.ctx.depth_texture((shadow_size, shadow_size))
        shadow_tex.compare_func = ""
        shadow_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        shadow_tex.repeat_x = False
        shadow_tex.repeat_y = False
        shadow_fbo = self.ctx.framebuffer(depth_attachment=shadow_tex)

        key_dir = normalize(np.array(preset["key_dir"], dtype=np.float64))
        fill_dir = normalize(np.array(preset["fill_dir"], dtype=np.float64))
        rim_dir = normalize(np.array(preset["rim_dir"], dtype=np.float64))

        light_eye = s_center + key_dir * (s_radius * 3.0)
        light_view = mat4_look_at(light_eye, s_center, (0.0, 1.0, 0.0))
        sr = s_radius * 1.42
        light_proj = mat4_ortho(-sr, sr, -sr, sr, s_radius * 0.15, s_radius * 7.0)
        light_vp = light_proj @ light_view

        use_shadows = shadows and mode in ("pbr", "slice", "camera", "tour", "hero", "closeup", "isolate", "catalog", "minimap")
        if use_shadows:
            shadow_fbo.use()
            self.ctx.viewport = (0, 0, shadow_size, shadow_size)
            self.ctx.enable(moderngl.DEPTH_TEST)
            self.ctx.disable(moderngl.BLEND)
            shadow_fbo.clear(depth=1.0)
            self.prog_shadow["u_light_vp"].write(np.ascontiguousarray(light_vp.T, dtype=np.float32).tobytes())
            for b in batches:
                if b.is_transparent:
                    continue
                b.vao_shadow.render(moderngl.TRIANGLES, instances=b.instance_count)

        # HDR Float16 MSAA FBO + HDR Resolve + Half-Res Ping-Pong Bloom + Final LDR Output FBO
        msaa_samples = 4
        try:
            col_rb = self.ctx.renderbuffer((width, height), components=4, samples=msaa_samples, dtype="f2")
            dep_rb = self.ctx.depth_renderbuffer((width, height), samples=msaa_samples)
            msaa_fbo = self.ctx.framebuffer(color_attachments=[col_rb], depth_attachment=dep_rb)
        except Exception:
            col_rb = self.ctx.renderbuffer((width, height), components=4, dtype="f2")
            dep_rb = self.ctx.depth_renderbuffer((width, height))
            msaa_fbo = self.ctx.framebuffer(color_attachments=[col_rb], depth_attachment=dep_rb)

        hdr_tex = self.ctx.texture((width, height), 4, dtype="f2")
        hdr_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        hdr_tex.repeat_x = False
        hdr_tex.repeat_y = False
        hdr_fbo = self.ctx.framebuffer(color_attachments=[hdr_tex])

        bw, bh = max(width // 2, 32), max(height // 2, 32)
        bloom_t0 = self.ctx.texture((bw, bh), 4, dtype="f2")
        bloom_t1 = self.ctx.texture((bw, bh), 4, dtype="f2")
        for bt in (bloom_t0, bloom_t1):
            bt.filter = (moderngl.LINEAR, moderngl.LINEAR)
            bt.repeat_x = False
            bt.repeat_y = False
        bloom_f0 = self.ctx.framebuffer(color_attachments=[bloom_t0])
        bloom_f1 = self.ctx.framebuffer(color_attachments=[bloom_t1])

        ldr_tex = self.ctx.texture((width, height), 4, dtype="f1")
        ldr_fbo = self.ctx.framebuffer(color_attachments=[ldr_tex])

        # Ground plane at scene min_y
        g_rad = max(s_radius * 2.2, 0.5)
        gy = float(bmin[1]) - 0.0005 * s_radius
        gx0, gx1 = s_center[0] - g_rad, s_center[0] + g_rad
        gz0, gz1 = s_center[2] - g_rad, s_center[2] + g_rad
        g_verts = np.array(
            [[gx0, gy, gz0], [gx1, gy, gz0], [gx1, gy, gz1], [gx0, gy, gz0], [gx1, gy, gz1], [gx0, gy, gz1]],
            dtype=np.float32,
        )
        g_vbo = self.ctx.buffer(g_verts.tobytes())
        g_vao = self.ctx.vertex_array(self.prog_ground, [(g_vbo, "3f", "in_position")])
        raw_step = s_radius * 0.28
        nice_steps = [0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0]
        grid_step = min(nice_steps, key=lambda x: abs(x - raw_step))

        # Static shader uniforms
        self.prog_pbr["u_key_dir"].value = tuple(key_dir.tolist())
        self.prog_pbr["u_key_color"].value = preset["key_color"]
        self.prog_pbr["u_fill_dir"].value = tuple(fill_dir.tolist())
        self.prog_pbr["u_fill_color"].value = preset["fill_color"]
        self.prog_pbr["u_rim_dir"].value = tuple(rim_dir.tolist())
        self.prog_pbr["u_rim_color"].value = preset["rim_color"]
        self.prog_pbr["u_ambient_sky"].value = preset["ambient_sky"]
        self.prog_pbr["u_ambient_gnd"].value = preset["ambient_gnd"]
        self.prog_pbr["u_light_vp"].write(np.ascontiguousarray(light_vp.T, dtype=np.float32).tobytes())
        self.prog_pbr["u_use_shadows"].value = 1 if use_shadows else 0
        self.prog_pbr["u_albedo_tex"].value = 0
        self.prog_pbr["u_mr_tex"].value = 1
        self.prog_pbr["u_normal_tex"].value = 2
        self.prog_pbr["u_shadow_map"].value = 3

        if clip_plane is not None:
            cn = normalize(as_vec3(clip_plane[0]))
            self.prog_pbr["u_clip_enabled"].value = 1
            self.prog_pbr["u_clip_normal"].value = tuple(cn.tolist())
            self.prog_pbr["u_clip_offset"].value = float(clip_plane[1])
        else:
            self.prog_pbr["u_clip_enabled"].value = 0
            self.prog_pbr["u_clip_normal"].value = (0.0, 1.0, 0.0)
            self.prog_pbr["u_clip_offset"].value = 1e9

        images: list[Image.Image] = []
        aspect = width / max(height, 1)

        try:
            for vcfg in views:
                eye = as_vec3(vcfg["eye"])
                target = as_vec3(vcfg["target"])
                up = as_vec3(vcfg.get("up", (0.0, 1.0, 0.0)))
                ortho = bool(vcfg.get("ortho", False))
                v_mode = str(vcfg.get("mode", mode))
                v_light = LIGHTING_PRESETS.get(str(vcfg.get("lighting", lighting)), preset)

                view_m = mat4_look_at(eye, target, up)
                dist = max(float(np.linalg.norm(eye - target)), 0.02)
                if ortho:
                    half_h = float(vcfg.get("ortho_half_h", s_radius * 1.18))
                    half_w = half_h * aspect
                    proj_m = mat4_ortho(-half_w, half_w, -half_h, half_h, max(dist * 0.008, 0.005), dist * 8.0 + s_radius * 5.0)
                else:
                    fov = float(vcfg.get("fov", 38.0))
                    proj_m = mat4_perspective(fov, aspect, max(dist * 0.008, 0.004), dist * 8.0 + s_radius * 6.0)
                vp = proj_m @ view_m

                is_hdr = v_mode not in ("part_id", "wireframe", "xray")

                msaa_fbo.use()
                self.ctx.viewport = (0, 0, width, height)
                self.ctx.clear(0.05, 0.06, 0.08, 1.0, depth=1.0)

                # 1. Sky / Studio Gradient Background (linearized in HDR mode so ACES keeps rich sky hues!)
                self.ctx.disable(moderngl.DEPTH_TEST)
                self.ctx.disable(moderngl.BLEND)

                def _bg_c(rgb: tuple[float, float, float], hdr: bool = is_hdr) -> tuple[float, float, float]:
                    return tuple(float(c ** 2.2) for c in rgb) if hdr else rgb

                if v_mode == "xray":
                    self.prog_bg["u_top_color"].value = (0.03, 0.05, 0.09)
                    self.prog_bg["u_mid_color"].value = (0.05, 0.08, 0.14)
                    self.prog_bg["u_bot_color"].value = (0.07, 0.11, 0.17)
                elif v_mode == "part_id":
                    self.prog_bg["u_top_color"].value = (0.14, 0.15, 0.18)
                    self.prog_bg["u_mid_color"].value = (0.18, 0.20, 0.24)
                    self.prog_bg["u_bot_color"].value = (0.20, 0.22, 0.26)
                else:
                    self.prog_bg["u_top_color"].value = _bg_c(v_light["sky_top"])
                    self.prog_bg["u_mid_color"].value = _bg_c(v_light["sky_mid"])
                    self.prog_bg["u_bot_color"].value = _bg_c(v_light["sky_bot"])
                self.vao_bg.render(moderngl.TRIANGLES, vertices=3)

                self.ctx.enable(moderngl.DEPTH_TEST)
                shadow_tex.use(location=3)

                # 2. Ground shadow catcher + metric grid
                v_ground = bool(vcfg.get("show_ground", show_ground))
                if v_ground and v_mode not in ("xray", "minimap") and scene.terrain is None and lighting == "studio":
                    self.ctx.enable(moderngl.BLEND)
                    self.ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
                    self.ctx.depth_mask = False
                    self.prog_ground["u_vp"].write(np.ascontiguousarray(vp.T, dtype=np.float32).tobytes())
                    self.prog_ground["u_light_vp"].write(np.ascontiguousarray(light_vp.T, dtype=np.float32).tobytes())
                    self.prog_ground["u_center"].value = tuple(s_center.tolist())
                    self.prog_ground["u_radius"].value = float(g_rad)
                    self.prog_ground["u_grid_step"].value = float(grid_step)
                    self.prog_ground["u_bg_color"].value = _bg_c((0.20, 0.24, 0.30))
                    self.prog_ground["u_shadow_map"].value = 3
                    self.prog_ground["u_use_shadows"].value = 1 if use_shadows else 0
                    g_vao.render(moderngl.TRIANGLES)
                    self.ctx.depth_mask = True

                # 3. Hardware-instanced batch draw!
                self.prog_pbr["u_vp"].write(np.ascontiguousarray(vp.T, dtype=np.float32).tobytes())
                self.prog_pbr["u_cam_pos"].value = tuple(eye.tolist())

                def _draw_batches(shader_mode: int, transparent_pass: bool, wire: bool = False) -> None:
                    self.prog_pbr["u_mode"].value = shader_mode
                    self.ctx.wireframe = wire
                    if wire:
                        self.ctx.enable(moderngl.BLEND)
                        self.ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
                    elif shader_mode == 4:
                        self.ctx.enable(moderngl.BLEND)
                        self.ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
                        self.ctx.depth_mask = False
                    elif transparent_pass:
                        self.ctx.enable(moderngl.BLEND)
                        self.ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
                        self.ctx.depth_mask = False
                    else:
                        self.ctx.disable(moderngl.BLEND)
                        self.ctx.depth_mask = True

                    for b in batches:
                        if shader_mode != 4 and not wire and (b.is_transparent != transparent_pass):
                            continue
                        mat = b.material
                        self.prog_pbr["u_base_color"].value = tuple(float(c) for c in mat.base_color)
                        self.prog_pbr["u_metallic"].value = float(mat.metallic)
                        self.prog_pbr["u_roughness"].value = float(mat.roughness)
                        self.prog_pbr["u_emissive"].value = tuple(float(c) for c in mat.emissive)
                        self.prog_pbr["u_use_vcolor"].value = 1 if (mat.use_vertex_colors and b.has_vcolor) else 0
                        self.prog_pbr["u_uv_tiling"].value = (float(mat.uv_tiling[0]), float(mat.uv_tiling[1]))
                        self.prog_pbr["u_normal_strength"].value = float(mat.normal_strength)
                        self.prog_pbr["u_part_color"].value = b.part_color
                        if b.textures is not None and shader_mode == 0:
                            t_alb, t_mr, t_nor = b.textures
                            t_alb.use(location=0)
                            t_mr.use(location=1)
                            t_nor.use(location=2)
                            self.prog_pbr["u_use_tex"].value = 1
                        else:
                            self.prog_pbr["u_use_tex"].value = 0

                        b.vao_pbr.render(moderngl.TRIANGLES, instances=b.instance_count)

                    self.ctx.wireframe = False
                    self.ctx.depth_mask = True

                if v_mode == "xray":
                    _draw_batches(4, transparent_pass=False)
                elif v_mode == "part_id":
                    _draw_batches(1, transparent_pass=False)
                    _draw_batches(1, transparent_pass=True)
                elif v_mode == "wireframe":
                    _draw_batches(2, transparent_pass=False)
                    _draw_batches(3, transparent_pass=False, wire=True)
                else:
                    _draw_batches(0, transparent_pass=False)
                    _draw_batches(0, transparent_pass=True)

                # 4. Resolve MSAA -> HDR texture
                self.ctx.copy_framebuffer(hdr_fbo, msaa_fbo)
                self.ctx.disable(moderngl.DEPTH_TEST)
                self.ctx.disable(moderngl.BLEND)

                # 5. Separable Optical Bloom Pass (only for HDR PBR views!)
                if is_hdr and v_light["bloom"] > 0.01:
                    bloom_f0.use()
                    self.ctx.viewport = (0, 0, bw, bh)
                    hdr_tex.use(location=0)
                    self.prog_bloom_ext["u_hdr"].value = 0
                    self.prog_bloom_ext["u_threshold"].value = 1.15
                    self.vao_bloom_ext.render(moderngl.TRIANGLES, vertices=3)

                    for _ in range(2):
                        # Horizontal blur
                        bloom_f1.use()
                        bloom_t0.use(location=0)
                        self.prog_blur["u_tex"].value = 0
                        self.prog_blur["u_dir"].value = (1.0, 0.0)
                        self.vao_blur.render(moderngl.TRIANGLES, vertices=3)
                        # Vertical blur
                        bloom_f0.use()
                        bloom_t1.use(location=0)
                        self.prog_blur["u_tex"].value = 0
                        self.prog_blur["u_dir"].value = (0.0, 1.0)
                        self.vao_blur.render(moderngl.TRIANGLES, vertices=3)

                # 6. Final ACES Filmic Tone Mapping + Bloom Composite -> LDR RGBA8
                ldr_fbo.use()
                self.ctx.viewport = (0, 0, width, height)
                hdr_tex.use(location=0)
                bloom_t0.use(location=1)
                self.prog_tonemap["u_hdr"].value = 0
                self.prog_tonemap["u_bloom"].value = 1
                self.prog_tonemap["u_exposure"].value = float(v_light["exposure"])
                self.prog_tonemap["u_bloom_strength"].value = float(v_light["bloom"]) if is_hdr else 0.0
                self.prog_tonemap["u_is_hdr"].value = 1 if is_hdr else 0
                self.vao_tonemap.render(moderngl.TRIANGLES, vertices=3)

                raw = ldr_fbo.read(components=4, dtype="f1")
                img = Image.frombytes("RGBA", (width, height), raw).transpose(Image.FLIP_TOP_BOTTOM).convert("RGB")
                images.append(img)
        finally:
            self._release_batches(batches)
            self._release_textures()
            g_vao.release()
            g_vbo.release()
            msaa_fbo.release()
            col_rb.release()
            dep_rb.release()
            hdr_fbo.release()
            hdr_tex.release()
            bloom_f0.release()
            bloom_f1.release()
            bloom_t0.release()
            bloom_t1.release()
            ldr_fbo.release()
            ldr_tex.release()
            shadow_fbo.release()
            shadow_tex.release()

        return images, legend
