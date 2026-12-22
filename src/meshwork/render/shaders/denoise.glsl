#version 430
// Variance-guided a-trous filter on albedo-demodulated light. Pass 0 also removes isolated fireflies.
layout(local_size_x = 8, local_size_y = 8) in;

uniform sampler2D u_src;    // pass 0: summed radiance; later: demodulated log light, variance in alpha
uniform sampler2D u_albedo; // summed albedo, summed squared luminance in alpha
uniform sampler2D u_normal; // summed normal
uniform ivec2 u_offset;
uniform float u_samples;
uniform int u_pass;         // 0 prepare, 1..N filter, -1 remodulate
uniform int u_step;
layout(rgba32f, binding = 3) writeonly uniform image2D u_dst;

float lum(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }
vec3 alb(ivec2 p) { return max(texelFetch(u_albedo, p, 0).rgb / u_samples, vec3(0.02)); }
vec3 nor(ivec2 p) { return texelFetch(u_normal, p, 0).rgb / u_samples; }
vec3 light(ivec2 p) { return log(1.0 + max(texelFetch(u_src, p, 0).rgb / u_samples / alb(p), vec3(0.0))); }

void main() {
    ivec2 size = textureSize(u_src, 0), top = size - 1;
    ivec2 p = ivec2(gl_GlobalInvocationID.xy) + u_offset;
    if (p.x >= size.x || p.y >= size.y) return;

    if (u_pass == 0) {
        vec3 c = light(p), hi = vec3(0.0), lo = vec3(1e9);
        float near = 0.0;
        for (int y = -1; y <= 1; ++y) for (int x = -1; x <= 1; ++x) {
            if (x == 0 && y == 0) continue;
            vec3 q = light(clamp(p + ivec2(x, y), ivec2(0), top));
            float l = lum(q);
            if (l > near) { near = l; hi = q; }
        }
        if (lum(c) > near * 1.05 + 0.02) c = hi; // brighter than all eight neighbours: a firefly
        float mean = lum(texelFetch(u_src, p, 0).rgb) / u_samples;
        float var = max(texelFetch(u_albedo, p, 0).a / u_samples - mean * mean, 0.0) / u_samples;
        float g = lum(alb(p)) + mean; // d log(1 + x / a) = dx / (a + x)
        imageStore(u_dst, p, vec4(c, var / (g * g)));
        return;
    }
    vec4 c = texelFetch(u_src, p, 0);
    if (u_pass < 0) {
        imageStore(u_dst, p, vec4((exp(c.rgb) - 1.0) * alb(p), 1.0));
        return;
    }

    float v = 0.0, vw = 0.0;
    for (int y = -1; y <= 1; ++y) for (int x = -1; x <= 1; ++x) {
        float w = (x == 0 ? 2.0 : 1.0) * (y == 0 ? 2.0 : 1.0);
        v += w * texelFetch(u_src, clamp(p + ivec2(x, y), ivec2(0), top), 0).a;
        vw += w;
    }
    float sigma = 4.0 * sqrt(v / vw) + 0.004;
    vec3 n = nor(p), a = alb(p);
    const float K[3] = float[](0.375, 0.25, 0.0625);
    vec3 sum = vec3(0.0);
    float sw = 0.0, sv = 0.0;
    for (int y = -2; y <= 2; ++y) for (int x = -2; x <= 2; ++x) {
        ivec2 q = p + ivec2(x, y) * u_step;
        if (any(lessThan(q, ivec2(0))) || any(greaterThan(q, top))) continue;
        vec4 s = texelFetch(u_src, q, 0);
        vec3 dn = nor(q) - n, da = alb(q) - a;
        float w = K[abs(x)] * K[abs(y)]
            * exp(-dot(dn, dn) * 45.0 - dot(da, da) * 50.0 - length(s.rgb - c.rgb) * 0.6 / sigma);
        sum += s.rgb * w;
        sv += s.a * w * w;
        sw += w;
    }
    imageStore(u_dst, p, vec4(sum / sw, sv / (sw * sw)));
}
