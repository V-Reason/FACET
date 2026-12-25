// Local 2D-RBF Fragment Shader (model_type=3, P0, FR-03, FR-13, LLD v1.2).
// - Cell coordinates p = uv * G in [0, G]^2.
// - 3x3 neighborhood with strict out-of-bounds skip (0 <= ix < G, 0 <= iy < G).
// - Pre-constrained FP16 row-major [G, G, 10] SSBO: (du, dv, log_gamma, v_0..6).

#include "common_ggx.slang"

struct RBFMeta {
    uint grid_res;
    uint pad0;
    uint pad1;
    uint pad2;
};

[[vk::push_constant]] ConstantBuffer<FacetPushConstants> pc;
[[vk::binding(0, 0)]] ConstantBuffer<RBFMeta> meta;
[[vk::binding(1, 0)]] ByteAddressBuffer gridBuf;

DecodedPBR decode_local_rbf(float2 uv) {
    int G = int(meta.grid_res);
    float2 p = uv * float(G);
    int i0 = clamp(int(floor(p.x)), 0, G - 1);
    int j0 = clamp(int(floor(p.y)), 0, G - 1);

    float acc[7] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    float w_sum = 1e-6f;

    [unroll]
    for (int dy = -1; dy <= 1; ++dy) {
        int iy = j0 + dy;
        if (iy < 0 || iy >= G) continue;
        [unroll]
        for (int dx = -1; dx <= 1; ++dx) {
            int ix = i0 + dx;
            if (ix < 0 || ix >= G) continue;

            uint base = uint(iy * G + ix) * 10u;
            float du    = load_f16_elem(gridBuf, base + 0u);
            float dv    = load_f16_elem(gridBuf, base + 1u);
            float log_g = load_f16_elem(gridBuf, base + 2u);

            float cx = float(ix) + 0.5f + du;
            float cy = float(iy) + 0.5f + dv;
            float ddx = p.x - cx;
            float ddy = p.y - cy;
            float dist2 = ddx * ddx + ddy * ddy;
            float w = exp(-exp(log_g) * dist2);
            w_sum += w;

            [unroll]
            for (int c = 0; c < 7; ++c) {
                acc[c] += w * load_f16_elem(gridBuf, base + 3u + uint(c));
            }
        }
    }

    float inv_w = 1.0f / w_sum;
    return clamp_raw7(
        acc[0] * inv_w, acc[1] * inv_w, acc[2] * inv_w,
        acc[3] * inv_w, acc[4] * inv_w, acc[5] * inv_w, acc[6] * inv_w
    );
}

[shader("fragment")]
RelitOutput fragRelit(float4 sv_pos : SV_Position) {
    float2 uv = sv_pos.xy / float2(float(pc.out_width), float(pc.out_height));
    DecodedPBR mat = decode_local_rbf(uv);
    RelitOutput o;
    o.color = float4(shade_cook_torrance_ggx_fp32(mat, pc.view_dir.xyz, pc.light_dir.xyz, pc.irradiance.rgb), 1.0f);
    return o;
}

[shader("fragment")]
RawMRTOutput fragRaw(float4 sv_pos : SV_Position) {
    float2 uv = sv_pos.xy / float2(float(pc.out_width), float(pc.out_height));
    DecodedPBR mat = decode_local_rbf(uv);
    RawMRTOutput o;
    o.rt0 = float4(mat.albedo_lin, mat.normal_xy.x);
    o.rt1 = float4(mat.normal_xy.y, mat.roughness, mat.metallic, 0.0f);
    return o;
}
