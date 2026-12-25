// Strict FP32 Cook-Torrance GGX shading, Reinhard tonemapping, and IEC 61966-2-1 sRGB OETF.
// Line-for-line equivalent to py_facet/rendering/ggx.py (DR-03, FR-07, NFR-02, ADR-001).

#pragma once

static const float FACET_PI = 3.14159265358979323846f;
static const float FACET_MIN_ALPHA = 0.0016f; // 0.04^2

struct FacetPushConstants {
    uint out_width;
    uint out_height;
    uint dump_raw;       // 0 = relit sRGB, 1 = raw 7-ch MRT
    uint reserved0;
    float4 view_dir;     // xyz = unit view vector
    float4 light_dir;    // xyz = unit light vector
    float4 irradiance;   // rgb = linear light irradiance
};

struct RawMRTOutput {
    float4 rt0 : SV_Target0; // (albedo_r, albedo_g, albedo_b, normal_x)
    float4 rt1 : SV_Target1; // (normal_y, roughness, metallic, 0.0)
};

struct RelitOutput {
    float4 color : SV_Target0; // (srgb_r, srgb_g, srgb_b, 1.0)
};

struct DecodedPBR {
    float3 albedo_lin;
    float2 normal_xy;
    float roughness;
    float metallic;
};

DecodedPBR clamp_raw7(float y0, float y1, float y2, float y3, float y4, float y5, float y6) {
    DecodedPBR p;
    p.albedo_lin = clamp(float3(y0, y1, y2), 0.0f, 1.0f);
    p.normal_xy  = clamp(float2(y3, y4), -1.0f, 1.0f);
    p.roughness  = clamp(y5, 0.0f, 1.0f);
    p.metallic   = clamp(y6, 0.0f, 1.0f);
    return p;
}

float3 reconstruct_normal_xyz_fp32(float2 normal_xy) {
    float2 xy = normal_xy;
    float xy_sq = dot(xy, xy);
    float scale = rsqrt(max(xy_sq, 1.0f));
    xy *= scale;
    xy_sq = dot(xy, xy);
    float nz = sqrt(max(1.0f - xy_sq, 1e-8f));
    float3 xyz = float3(xy, nz);
    float inv_len = rsqrt(max(dot(xyz, xyz), 1e-16f));
    return xyz * inv_len;
}

float3 reinhard_tonemap_fp32(float3 radiance) {
    float3 c = max(radiance, 0.0f);
    return c / (1.0f + c);
}

float linear_to_srgb_scalar(float linear_val) {
    float x = clamp(linear_val, 0.0f, 1.0f);
    if (x <= 0.0031308f) {
        return 12.92f * x;
    }
    return 1.055f * pow(max(x, 1e-12f), 1.0f / 2.4f) - 0.055f;
}

float3 linear_to_srgb_fp32(float3 linear_rgb) {
    return float3(
        linear_to_srgb_scalar(linear_rgb.r),
        linear_to_srgb_scalar(linear_rgb.g),
        linear_to_srgb_scalar(linear_rgb.b)
    );
}

float3 shade_cook_torrance_ggx_fp32(
    DecodedPBR mat,
    float3 view_dir,
    float3 light_dir,
    float3 irradiance
) {
    float3 alb = clamp(mat.albedo_lin, 0.0f, 1.0f);
    float r = clamp(mat.roughness, 0.0f, 1.0f);
    float m = clamp(mat.metallic, 0.0f, 1.0f);
    float3 N = reconstruct_normal_xyz_fp32(mat.normal_xy);

    float3 V = normalize(view_dir);
    float3 L = normalize(light_dir);
    float3 H = normalize(V + L);

    float ndotv = clamp(dot(N, V), 1e-4f, 1.0f);
    float ndotl_raw = dot(N, L);
    float ndotl = clamp(ndotl_raw, 0.0f, 1.0f);
    float ndoth = clamp(dot(N, H), 0.0f, 1.0f);
    float vdoth = clamp(dot(V, H), 0.0f, 1.0f);

    float alpha = max(r * r, FACET_MIN_ALPHA);
    float alpha2 = alpha * alpha;

    // 1. Trowbridge-Reitz GGX NDF
    float denom_d = (ndoth * ndoth) * (alpha2 - 1.0f) + 1.0f;
    float D = alpha2 / (FACET_PI * denom_d * denom_d + 1e-12f);

    // 2. Height-Correlated Smith Visibility
    float ndotl_safe = max(ndotl, 1e-4f);
    float lambda_v = ndotl_safe * sqrt(ndotv * ndotv * (1.0f - alpha2) + alpha2);
    float lambda_l = ndotv * sqrt(ndotl_safe * ndotl_safe * (1.0f - alpha2) + alpha2);
    float Vis = 0.5f / (lambda_v + lambda_l + 1e-7f);

    // 3. Schlick Fresnel
    float3 f0 = 0.04f * (1.0f - m) + alb * m;
    float om_vh = clamp(1.0f - vdoth, 0.0f, 1.0f);
    float pow5 = om_vh * om_vh * om_vh * om_vh * om_vh;
    float3 F_term = f0 + (1.0f - f0) * pow5;

    float3 brdf_spec = (D * Vis) * F_term;
    float3 brdf_diff = ((1.0f - m) * (1.0f - F_term)) * alb / FACET_PI;

    float lit_mask = (ndotl_raw > 0.0f) ? 1.0f : 0.0f;
    float3 rad_total = (brdf_diff + brdf_spec) * irradiance * (ndotl * lit_mask);

    float3 rgb_tm = reinhard_tonemap_fp32(rad_total);
    return linear_to_srgb_fp32(rgb_tm);
}

// Helper to load a single FP16 element by element index from a ByteAddressBuffer.
float load_f16_elem(ByteAddressBuffer buf, uint elem_idx) {
    uint word = buf.Load((elem_idx >> 1) << 2);
    uint half_bits = ((elem_idx & 1u) != 0u) ? (word >> 16) : (word & 0xFFFFu);
    return f16tof32(half_bits);
}

// Helper to load a single UINT8 element by byte index from a ByteAddressBuffer.
float load_u8_unorm(ByteAddressBuffer buf, uint byte_idx) {
    uint word = buf.Load(byte_idx & ~3u);
    uint shift = (byte_idx & 3u) << 3;
    uint byte_val = (word >> shift) & 0xFFu;
    return float(byte_val) * (1.0f / 255.0f);
}
