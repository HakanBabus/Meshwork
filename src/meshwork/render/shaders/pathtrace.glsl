#version 430
// Meshwork path tracer: two-level BVH, GGX metal/roughness + clearcoat + glass, environment and mesh-light NEE with MIS.
layout(local_size_x = 8, local_size_y = 8) in;

struct Node { vec3 mn; uint first; vec3 mx; uint count; };
struct Tri { vec4 v0; vec4 e1; vec4 e2; };
struct Attr { uvec4 n; uvec4 c; vec4 uvA; vec4 uvB; uvec4 edge; };
struct Inst { vec4 w2o[3]; vec4 o2w[3]; uvec4 ref; vec4 tint; }; // ref: blas root, material
struct Mat { vec4 base; vec4 emis; vec4 surf; vec4 coat; vec4 uv; ivec4 tex; };
struct Light { vec4 a; vec4 e1; vec4 e2; vec4 emis; }; // a.w = cdf, e1.w = area, e2.w = pick probability

layout(std430, binding = 0) readonly buffer B0 { Node nodes[]; };
layout(std430, binding = 1) readonly buffer B1 { Tri tris[]; };
layout(std430, binding = 2) readonly buffer B2 { Attr attrs[]; };
layout(std430, binding = 3) readonly buffer B3 { Inst insts[]; };
layout(std430, binding = 4) readonly buffer B4 { Mat mats[]; };
layout(std430, binding = 5) readonly buffer B5 { uint texels[]; };
layout(std430, binding = 6) readonly buffer B6 { float env_cdf[]; }; // H row values, then H * W column values
layout(std430, binding = 7) readonly buffer B7 { Light lights[]; };

layout(rgba32f, binding = 0) uniform image2D u_color;
layout(rgba32f, binding = 1) uniform image2D u_albedo;
layout(rgba32f, binding = 2) uniform image2D u_normal;

uniform sampler2D u_env;
uniform ivec2 u_env_size;
uniform ivec2 u_offset;
uniform ivec2 u_size;
uniform uint u_frame;
uniform int u_bounces;
uniform uint u_tlas_root;
uniform uint u_tlas_count;
uniform int u_light_count;
uniform int u_has_transparent;
uniform vec3 u_eye;
uniform vec3 u_right;
uniform vec3 u_up;
uniform vec3 u_forward;
uniform vec2 u_tan; // half extents at unit distance, or in metres when orthographic
uniform int u_ortho;
uniform float u_aperture;
uniform float u_focus;
uniform int u_ground;
uniform float u_ground_y;
uniform vec4 u_floor; // rgb, roughness
uniform vec4 u_stage; // centre xz, radius, fade
uniform int u_backdrop;
uniform vec3 u_back_horizon;
uniform vec3 u_back_zenith;
uniform float u_bevel;
uniform float u_eps;

const float PI = 3.14159265359;
const float INF = 1e30;

uint g_rng;
float rnd() {
    g_rng = g_rng * 747796405u + 2891336453u;
    uint w = ((g_rng >> ((g_rng >> 28u) + 4u)) ^ g_rng) * 277803737u;
    return float((w >> 22u) ^ w) * 2.3283064365386963e-10;
}

float lum(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }
vec3 toLinear(vec3 c) { return pow(max(c, vec3(0.0)), vec3(2.2)); }

vec3 octDecode(uint p) {
    vec2 f = unpackSnorm2x16(p);
    vec3 n = vec3(f, 1.0 - abs(f.x) - abs(f.y));
    float t = max(-n.z, 0.0);
    n.xy += mix(vec2(t), vec2(-t), greaterThanEqual(n.xy, vec2(0.0)));
    return normalize(n);
}

mat3 basis(vec3 n) {
    float s = n.z >= 0.0 ? 1.0 : -1.0;
    float a = -1.0 / (s + n.z);
    float b = n.x * n.y * a;
    return mat3(vec3(1.0 + s * n.x * n.x * a, s * b, -s * n.x), vec3(b, s + n.y * n.y * a, -n.y), n);
}

// ---------------------------------------------------------------- traversal
struct Hit { float t; float u; float v; uint tri; uint inst; };

float slab(vec3 o, vec3 inv, vec3 mn, vec3 mx, float tmax) {
    vec3 a = (mn - o) * inv, b = (mx - o) * inv;
    vec3 lo = min(a, b), hi = max(a, b);
    float t0 = max(max(lo.x, lo.y), max(lo.z, 0.0));
    float t1 = min(min(hi.x, hi.y), min(hi.z, tmax));
    return t0 <= t1 * 1.0000004 ? t0 : INF;
}

vec3 safeInv(vec3 d) {
    return 1.0 / mix(d, vec3(1e-20), lessThan(abs(d), vec3(1e-20)));
}

bool blas(uint root, vec3 o, vec3 d, uint inst, bool any_hit, inout Hit h) {
    uint stack[44];
    int sp = 0;
    vec3 inv = safeInv(d);
    uint cur = root;
    bool found = false;
    while (true) {
        Node n = nodes[cur];
        if (n.count > 0u) {
            for (uint i = n.first; i < n.first + n.count; ++i) {
                vec3 e1 = tris[i].e1.xyz, e2 = tris[i].e2.xyz;
                vec3 p = cross(d, e2);
                float det = dot(e1, p);
                if (det == 0.0) continue;
                float id = 1.0 / det;
                vec3 s = o - tris[i].v0.xyz;
                float u = dot(s, p) * id;
                if (u < 0.0 || u > 1.0) continue;
                vec3 q = cross(s, e1);
                float v = dot(d, q) * id;
                if (v < 0.0 || u + v > 1.0) continue;
                float t = dot(e2, q) * id;
                if (t > 0.0 && t < h.t) {
                    h = Hit(t, u, v, i, inst);
                    found = true;
                    if (any_hit) return true;
                }
            }
        } else {
            uint a = n.first, b = a + 1u;
            float ta = slab(o, inv, nodes[a].mn, nodes[a].mx, h.t);
            float tb = slab(o, inv, nodes[b].mn, nodes[b].mx, h.t);
            if (ta > tb) { float x = ta; ta = tb; tb = x; uint y = a; a = b; b = y; }
            if (ta < INF) {
                if (tb < INF && sp < 44) stack[sp++] = b;
                cur = a;
                continue;
            }
        }
        if (sp == 0) break;
        cur = stack[--sp];
    }
    return found;
}

bool trace(vec3 o, vec3 d, float tmax, bool any_hit, out Hit h) {
    h = Hit(tmax, 0.0, 0.0, 0u, 0u);
    if (u_tlas_count == 0u) return false;
    uint stack[44];
    int sp = 0;
    vec3 inv = safeInv(d);
    uint cur = u_tlas_root;
    bool found = false;
    if (slab(o, inv, nodes[cur].mn, nodes[cur].mx, tmax) == INF) return false;
    while (true) {
        Node n = nodes[cur];
        if (n.count > 0u) {
            for (uint i = n.first; i < n.first + n.count; ++i) {
                vec3 lo = vec3(dot(insts[i].w2o[0], vec4(o, 1.0)), dot(insts[i].w2o[1], vec4(o, 1.0)), dot(insts[i].w2o[2], vec4(o, 1.0)));
                vec3 ld = vec3(dot(insts[i].w2o[0].xyz, d), dot(insts[i].w2o[1].xyz, d), dot(insts[i].w2o[2].xyz, d));
                if (blas(insts[i].ref.x, lo, ld, i, any_hit, h)) {
                    found = true;
                    if (any_hit) return true;
                }
            }
        } else {
            uint a = n.first, b = a + 1u;
            float ta = slab(o, inv, nodes[a].mn, nodes[a].mx, h.t);
            float tb = slab(o, inv, nodes[b].mn, nodes[b].mx, h.t);
            if (ta > tb) { float x = ta; ta = tb; tb = x; uint y = a; a = b; b = y; }
            if (ta < INF) {
                if (tb < INF && sp < 44) stack[sp++] = b;
                cur = a;
                continue;
            }
        }
        if (sp == 0) break;
        cur = stack[--sp];
    }
    return found;
}

// ---------------------------------------------------------------- surfaces
struct Surf {
    vec3 p; vec3 ng; vec3 n; // ng faces the ray
    vec3 base; float metal; float rough;
    float trans; float ior; float coat; float coat_rough;
    float alpha; vec3 emis; bool inside; float light_pdf_area;
};

void texel(ivec4 tex, ivec2 q, out vec4 a, out vec4 b) {
    q = ivec2((q.x % tex.y + tex.y) % tex.y, (q.y % tex.z + tex.z) % tex.z);
    int i = tex.x + 2 * (q.y * tex.y + q.x);
    a = unpackUnorm4x8(texels[i]);
    b = unpackUnorm4x8(texels[i + 1]);
}

void sampleTex(ivec4 tex, vec2 uv, out vec4 a, out vec4 b) {
    vec2 x = vec2(uv.x, 1.0 - uv.y) * vec2(tex.yz) - 0.5; // v = 0 is the bottom row
    ivec2 q = ivec2(floor(x));
    vec2 f = x - vec2(q);
    vec4 a0, a1, a2, a3, b0, b1, b2, b3;
    texel(tex, q, a0, b0);
    texel(tex, q + ivec2(1, 0), a1, b1);
    texel(tex, q + ivec2(0, 1), a2, b2);
    texel(tex, q + ivec2(1, 1), a3, b3);
    a = mix(mix(a0, a1, f.x), mix(a2, a3, f.x), f.y);
    b = mix(mix(b0, b1, f.x), mix(b2, b3, f.x), f.y);
}

Surf surface(Hit h, vec3 o, vec3 d) {
    Inst I = insts[h.inst];
    Attr A = attrs[h.tri];
    Mat M = mats[I.ref.y];
    vec3 e1 = tris[h.tri].e1.xyz, e2 = tris[h.tri].e2.xyz;
    float w = 1.0 - h.u - h.v;
    mat3 nm = mat3(I.w2o[0].xyz, I.w2o[1].xyz, I.w2o[2].xyz); // columns of the inverse transpose
    vec3 ngo = cross(e1, e2);
    vec3 ng = normalize(nm * ngo);
    vec3 no = octDecode(A.n.x) * w + octDecode(A.n.y) * h.u + octDecode(A.n.z) * h.v;

    // Rounded-edge shading: bend normals towards the bisector near hard edges so they catch light.
    if (u_bevel > 0.0) {
        float s = length(vec3(I.o2w[0].x, I.o2w[1].x, I.o2w[2].x));
        float area2 = length(ngo);
        vec3 tall = area2 / max(vec3(length(e1), length(e2 - e1), length(e2)), vec3(1e-12)) * s;
        vec3 dist = vec3(h.v, w, h.u) * tall;
        vec3 reach = min(vec3(min(u_bevel, uintBitsToFloat(I.ref.z))), tall * 0.4); // never wider than the face itself
        for (int k = 0; k < 3; ++k) {
            uint e = A.edge[k];
            if (e != 0xFFFFFFFFu && dist[k] < reach[k]) no = mix(no, octDecode(e) * length(no), 1.0 - dist[k] / reach[k]);
        }
    }

    Surf s;
    s.p = o + d * h.t;
    vec3 n = normalize(nm * no);
    vec2 uv = A.uvA.xy * w + A.uvA.zw * h.u + A.uvB.xy * h.v;
    uv *= M.uv.xy;
    vec3 base = M.base.rgb * I.tint.rgb;
    s.alpha = M.base.a * I.tint.a;
    s.metal = M.surf.x;
    s.rough = M.surf.y;
    vec3 emis = M.emis.rgb;
    if ((M.tex.w & 1) != 0) {
        vec4 a, b;
        sampleTex(M.tex, uv, a, b);
        base *= a.rgb;
        s.rough = a.a;
        s.metal = b.b;
        if (dot(emis, emis) > 0.0) emis *= toLinear(a.rgb);
        vec3 mn = vec3((b.rg * 2.0 - 1.0) * M.coat.z, 0.0);
        if (dot(mn.xy, mn.xy) > 1e-5) {
            mn.z = sqrt(max(1.0 - dot(mn.xy, mn.xy), 0.05));
            vec2 d1 = A.uvA.zw - A.uvA.xy, d2 = A.uvB.xy - A.uvA.xy;
            float det = d1.x * d2.y - d1.y * d2.x;
            if (abs(det) > 1e-14) {
                vec3 to = (e1 * d2.y - e2 * d1.y) / det;
                vec3 t = vec3(dot(I.o2w[0].xyz, to), dot(I.o2w[1].xyz, to), dot(I.o2w[2].xyz, to));
                t = t - n * dot(n, t);
                if (dot(t, t) > 1e-16) {
                    t = normalize(t);
                    n = normalize(t * mn.x + cross(n, t) * (det > 0.0 ? mn.y : -mn.y) + n * mn.z);
                }
            }
        }
    }
    if ((M.tex.w & 2) != 0) {
        base *= (unpackUnorm4x8(A.c.x) * w + unpackUnorm4x8(A.c.y) * h.u + unpackUnorm4x8(A.c.z) * h.v).rgb;
    }
    s.base = clamp(toLinear(base), vec3(0.0), vec3(0.96));
    s.rough = clamp(s.rough, 0.03, 1.0);
    s.trans = M.surf.z;
    s.ior = M.surf.w;
    s.coat = M.coat.x;
    s.coat_rough = clamp(M.coat.y, 0.02, 1.0);
    s.emis = emis;
    s.inside = dot(ng, d) > 0.0;
    if (s.inside) { ng = -ng; n = -n; }
    // Keep the shading normal on the visible side.
    float nv = dot(n, -d);
    if (nv < 0.02) n = normalize(n - d * (0.02 - nv));
    s.ng = ng;
    s.n = n;
    s.light_pdf_area = 0.0;
    return s;
}

// ---------------------------------------------------------------- BSDF
float ggxD(float nh, float a) { float q = nh * nh * (a * a - 1.0) + 1.0; return a * a / max(PI * q * q, 1e-12); }
float lambda(float c, float a) { float c2 = c * c; return 0.5 * (sqrt(1.0 + a * a * max(1.0 - c2, 0.0) / max(c2, 1e-7)) - 1.0); }
vec3 schlick(vec3 f0, float c) { return f0 + (1.0 - f0) * pow(clamp(1.0 - c, 0.0, 1.0), 5.0); }

vec3 sampleVNDF(vec3 v, float a) {
    vec3 vh = normalize(vec3(a * v.x, a * v.y, v.z));
    float phi = 2.0 * PI * rnd();
    float z = (1.0 - rnd()) * (1.0 + vh.z) - vh.z;
    float r = sqrt(clamp(1.0 - z * z, 0.0, 1.0));
    vec3 h = vec3(r * cos(phi), r * sin(phi), z) + vh;
    return normalize(vec3(a * h.x, a * h.y, max(h.z, 1e-6)));
}

struct Lobes { float coat; float spec; float diff; vec3 f0; };

Lobes lobes(Surf s, float nv) {
    Lobes l;
    l.f0 = mix(vec3(0.04), s.base, s.metal);
    float fs = lum(schlick(l.f0, nv));
    float fc = s.coat * (0.04 + 0.96 * pow(1.0 - nv, 5.0));
    float d = lum(s.base) * (1.0 - s.metal) * (1.0 - fs);
    l.coat = fc > 0.0 ? max(fc, 0.12 * s.coat) : 0.0;
    l.spec = max(fs, 0.10);
    l.diff = d;
    float sum = l.coat + l.spec + l.diff;
    l.coat /= sum; l.spec /= sum; l.diff /= sum;
    return l;
}

// Returns f * cos and the solid-angle pdf for the reflective lobes.
vec3 evalBsdf(Surf s, Lobes l, vec3 v, vec3 L, out float pdf) {
    pdf = 0.0;
    float nl = dot(s.n, L), nv = max(dot(s.n, v), 1e-4);
    if (nl <= 0.0 || dot(s.ng, L) <= 0.0) return vec3(0.0);
    vec3 h = normalize(v + L);
    float nh = max(dot(s.n, h), 0.0), vh = max(dot(v, h), 0.0);
    float a = s.rough * s.rough;
    float lv = lambda(nv, a), ll = lambda(nl, a);
    float D = ggxD(nh, a);
    vec3 F = schlick(l.f0, vh);
    vec3 spec = F * D / (4.0 * nv * (1.0 + lv + ll));
    // Turquin-style compensation keeps rough metals from going dark.
    float ess = 1.0 - 0.45 * s.rough * s.rough * (1.0 - 0.4 * nv);
    spec *= 1.0 + l.f0 * (1.0 / ess - 1.0);
    vec3 diff = s.base * (1.0 - s.metal) * (1.0 - F) * nl / PI;
    vec3 f = spec + diff;
    pdf = l.spec * D / (4.0 * nv * (1.0 + lv)) + l.diff * nl / PI;
    if (s.coat > 0.0) {
        float ac = s.coat_rough * s.coat_rough;
        float cv = lambda(nv, ac), cl = lambda(nl, ac);
        float Dc = ggxD(nh, ac);
        float Fc = s.coat * (0.04 + 0.96 * pow(1.0 - vh, 5.0));
        f = f * (1.0 - Fc) + Fc * Dc / (4.0 * nv * (1.0 + cv + cl));
        pdf += l.coat * Dc / (4.0 * nv * (1.0 + cv));
    }
    return f;
}

vec3 sampleBsdf(Surf s, Lobes l, vec3 v) {
    mat3 B = basis(s.n);
    float r = rnd();
    if (r < l.diff) {
        float u = rnd(), phi = 2.0 * PI * rnd();
        return B * vec3(sqrt(u) * cos(phi), sqrt(u) * sin(phi), sqrt(1.0 - u));
    }
    float rough = r < l.diff + l.spec ? s.rough : s.coat_rough;
    vec3 h = B * sampleVNDF(v * B, rough * rough);
    return reflect(-v, h);
}

// ---------------------------------------------------------------- lights
vec2 envUv(vec3 d) { return vec2(atan(d.z, d.x) / (2.0 * PI) + 0.5, acos(clamp(d.y, -1.0, 1.0)) / PI); }
vec3 envAt(vec3 d) { return textureLod(u_env, envUv(d), 0.0).rgb; }

float envPdf(vec3 d) {
    vec2 uv = envUv(d);
    ivec2 q = clamp(ivec2(uv * vec2(u_env_size)), ivec2(0), u_env_size - 1);
    int W = u_env_size.x, H = u_env_size.y;
    float row = env_cdf[q.y] - (q.y > 0 ? env_cdf[q.y - 1] : 0.0);
    int b = H + q.y * W;
    float col = env_cdf[b + q.x] - (q.x > 0 ? env_cdf[b + q.x - 1] : 0.0);
    float st = max(sin((float(q.y) + 0.5) / float(H) * PI), 1e-4);
    return row * col * float(W) * float(H) / (2.0 * PI * PI * st);
}

int search(int base, int n, float x) {
    int lo = 0, hi = n - 1;
    while (lo < hi) { int m = (lo + hi) / 2; if (env_cdf[base + m] < x) lo = m + 1; else hi = m; }
    return lo;
}

vec3 envSample(out float pdf) {
    int W = u_env_size.x, H = u_env_size.y;
    int y = search(0, H, rnd());
    int x = search(H + y * W, W, rnd());
    float phi = ((float(x) + rnd()) / float(W) - 0.5) * 2.0 * PI;
    float th = (float(y) + rnd()) / float(H) * PI;
    vec3 d = vec3(sin(th) * cos(phi), cos(th), sin(th) * sin(phi));
    pdf = envPdf(d);
    return d;
}

float mis(float a, float b) { return a * a / max(a * a + b * b, 1e-20); }

// Straight-line visibility. Glass and alpha surfaces tint the light instead of blocking it.
vec3 visibility(vec3 o, vec3 d, float dist, out bool filtered) {
    filtered = false;
    Hit h;
    if (u_has_transparent == 0) return trace(o, d, dist, true, h) ? vec3(0.0) : vec3(1.0);
    vec3 T = vec3(1.0);
    for (int i = 0; i < 8; ++i) {
        if (!trace(o, d, dist, false, h)) return T;
        Mat M = mats[insts[h.inst].ref.y];
        vec4 b = M.base * insts[h.inst].tint;
        float open = max(M.surf.z, 1.0 - b.a);
        if (open < 0.02) return vec3(0.0);
        filtered = true;
        T *= open * mix(vec3(1.0), sqrt(toLinear(b.rgb)), M.surf.z) * 0.95;
        float step_t = h.t + u_eps;
        o += d * step_t;
        dist -= step_t;
        if (dist <= 0.0) return T;
    }
    return vec3(0.0);
}

vec3 directLight(Surf s, Lobes l, vec3 v) {
    vec3 sum = vec3(0.0);
    vec3 o = s.p + s.ng * u_eps;
    float pl, pb;
    bool filtered;
    vec3 L = envSample(pl);
    vec3 f = evalBsdf(s, l, v, L, pb);
    if (pl > 0.0 && lum(f) > 0.0 && (u_ground == 0 || L.y > 0.0 || s.p.y < u_ground_y)) {
        vec3 T = visibility(o, L, INF, filtered);
        if (lum(T) > 0.0) sum += T * f * envAt(L) / pl * (filtered ? 1.0 : mis(pl, pb));
    }
    if (u_light_count > 0) {
        float x = rnd();
        int lo = 0, hi = u_light_count - 1;
        while (lo < hi) { int m = (lo + hi) / 2; if (lights[m].a.w < x) lo = m + 1; else hi = m; }
        Light q = lights[lo];
        float r1 = sqrt(rnd()), r2 = rnd();
        vec3 p = q.a.xyz + q.e1.xyz * (1.0 - r1) + q.e2.xyz * (r1 * r2);
        vec3 to = p - o;
        float d2 = dot(to, to), dist = sqrt(d2);
        L = to / dist;
        float cl = abs(dot(normalize(cross(q.e1.xyz, q.e2.xyz)), L));
        f = evalBsdf(s, l, v, L, pb);
        if (cl > 1e-4 && lum(f) > 0.0) {
            pl = q.e2.w / q.e1.w * d2 / cl;
            vec3 T = visibility(o, L, dist - 2.0 * u_eps, filtered);
            if (lum(T) > 0.0) sum += T * f * q.emis.rgb / pl * (filtered ? 1.0 : mis(pl, pb));
        }
    }
    return sum;
}

vec3 backdrop(vec3 d) {
    if (u_backdrop == 0) return min(envAt(d), vec3(60.0));
    return mix(u_back_horizon, u_back_zenith, smoothstep(0.0, 0.75, abs(d.y)));
}

// ---------------------------------------------------------------- integrator
vec3 radiance(vec3 o, vec3 d, out vec3 aov_albedo, out vec3 aov_normal) {
    vec3 L = vec3(0.0), T = vec3(1.0);
    aov_albedo = vec3(0.0);
    aov_normal = vec3(0.0);
    bool sharp = true;      // the path so far is camera -> glass only
    float pdf = 0.0;        // pdf of the last BSDF sample, for MIS
    bool caustic = false;   // glass after a diffuse bounce: next-event estimation already covered it
    int skips = 0;
    for (int bounce = 0; bounce < u_bounces; ++bounce) {
        Hit h;
        bool hit = trace(o, d, INF, false, h);
        float tg = (u_ground == 1 && d.y < -1e-6) ? (u_ground_y - o.y) / d.y : INF;
        bool floor_hit = tg > 0.0 && tg < (hit ? h.t : INF) && tg < INF;

        if (!hit && !floor_hit) {
            if (sharp) {
                L += T * backdrop(d);
                if (bounce == 0) aov_albedo = min(backdrop(d), vec3(1.0));
            } else if (!caustic) {
                L += min(T * envAt(d) * mis(pdf, envPdf(d)), vec3(bounce > 1 ? 6.0 : 30.0));
            }
            break;
        }

        Surf s;
        float fade = 0.0;
        if (floor_hit) {
            s.p = o + d * tg;
            s.ng = vec3(0.0, 1.0, 0.0);
            s.n = s.ng;
            s.base = u_floor.rgb;
            s.metal = 0.0; s.rough = u_floor.a; s.trans = 0.0; s.ior = 1.5;
            s.coat = 0.0; s.coat_rough = 1.0; s.alpha = 1.0; s.emis = vec3(0.0); s.inside = false;
            fade = smoothstep(u_stage.z, u_stage.z * u_stage.w, length(s.p.xz - u_stage.xy));
            if (sharp && fade > 0.0) {
                L += T * fade * backdrop(vec3(d.x, u_backdrop == 0 ? 0.01 : max(-d.y, 0.0), d.z));
                T *= 1.0 - fade;
                if (fade > 0.995) { // the denoiser needs a colour here too, the same one as for the sky
                    aov_albedo = min(backdrop(d), vec3(1.0));
                    break;
                }
            }
        } else {
            s = surface(h, o, d);
        }

        if (s.alpha < 0.99 && s.trans < 0.01 && rnd() > s.alpha) {
            o = s.p - s.ng * u_eps;
            if (++skips < 12) bounce--;
            continue;
        }

        if (lum(s.emis) > 0.0) {
            // Mesh lights are also sampled directly, so weight BSDF hits by a matching light pdf.
            float w = 1.0;
            if (!sharp && u_light_count > 0 && !caustic) {
                float cl = max(abs(dot(s.ng, d)), 1e-4);
                w = mis(pdf, mats[insts[h.inst].ref.y].emis.w * h.t * h.t / cl);
            }
            if (!caustic) L += T * s.emis * w;
            if (sharp) { aov_albedo = min(s.emis, vec3(1.0)); aov_normal = s.n; }
            break;
        }

        vec3 v = -d;
        if (s.trans > 0.01 && rnd() < s.trans) {
            if (sharp && aov_normal == vec3(0.0)) aov_normal = s.n;
            float eta = s.inside ? s.ior : 1.0 / s.ior;
            vec3 m = s.n;
            if (s.rough > 0.08) m = basis(s.n) * sampleVNDF(v * basis(s.n), s.rough * s.rough);
            float c = clamp(dot(v, m), 0.0, 1.0);
            float k = 1.0 - eta * eta * (1.0 - c * c);
            float F = 1.0;
            if (k > 0.0) {
                float ct = sqrt(k);
                float rs = (eta * c - ct) / (eta * c + ct), rp = (eta * ct - c) / (eta * ct + c);
                F = 0.5 * (rs * rs + rp * rp);
            }
            if (rnd() < F) {
                d = reflect(d, m);
                o = s.p + s.ng * u_eps;
            } else {
                d = normalize(refract(d, m, eta));
                o = s.p - s.ng * u_eps;
                T *= sqrt(s.base);
            }
            if (!sharp) caustic = true;
            continue;
        }

        if (sharp) {
            aov_albedo = mix(mix(s.base, vec3(0.9), 0.0), backdrop(d), fade);
            aov_normal = s.n;
        }
        Lobes l = lobes(s, max(dot(s.n, v), 1e-4));
        vec3 direct = T * directLight(s, l, v);
        L += sharp ? direct : min(direct, vec3(5.0));

        vec3 nd = sampleBsdf(s, l, v);
        vec3 f = evalBsdf(s, l, v, nd, pdf);
        if (pdf <= 0.0 || lum(f) <= 0.0) break;
        T *= f / pdf;
        d = nd;
        o = s.p + s.ng * u_eps;
        sharp = false;
        caustic = false;
        if (bounce > 1) {
            float q = clamp(max(T.x, max(T.y, T.z)), 0.05, 1.0);
            if (rnd() > q) break;
            T /= q;
        }
    }
    return L;
}

void main() {
    ivec2 px = ivec2(gl_GlobalInvocationID.xy) + u_offset;
    if (px.x >= u_size.x || px.y >= u_size.y) return;
    g_rng = uint(px.x) * 1973u + uint(px.y) * 9277u + u_frame * 26699u + 1u;
    g_rng = (g_rng ^ 61u) ^ (g_rng >> 16u); g_rng *= 9u; g_rng ^= g_rng >> 4u; g_rng *= 0x27d4eb2du; g_rng ^= g_rng >> 15u;

    vec2 j = vec2(rnd() + rnd(), rnd() + rnd()) - 0.5; // tent filter
    vec2 ndc = (vec2(px) + j) / vec2(u_size) * 2.0 - 1.0;
    vec2 q = vec2(ndc.x, -ndc.y) * u_tan; // row 0 is the top
    vec3 o = u_eye, d;
    if (u_ortho == 1) {
        o += u_right * q.x + u_up * q.y;
        d = u_forward;
    } else {
        vec3 dir = u_forward + u_right * q.x + u_up * q.y;
        if (u_aperture > 0.0) {
            float r = u_aperture * sqrt(rnd()), a = 2.0 * PI * rnd();
            vec3 lens = u_right * (r * cos(a)) + u_up * (r * sin(a));
            dir = dir * u_focus - lens;
            o += lens;
        }
        d = normalize(dir);
    }
    vec3 alb, nor;
    vec3 c = radiance(o, d, alb, nor);
    if (any(isnan(c)) || any(isinf(c))) c = vec3(0.0);
    imageStore(u_color, px, imageLoad(u_color, px) + vec4(c, 1.0));
    float y = lum(c);
    imageStore(u_albedo, px, imageLoad(u_albedo, px) + vec4(alb, y * y));
    imageStore(u_normal, px, imageLoad(u_normal, px) + vec4(nor, 1.0));
}
