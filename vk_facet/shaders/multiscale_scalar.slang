// Multi-Scale Grid + Tiny MLP Scalar FP16 Fragment Shader (model_type=5, P0, FR-04, FR-13).
// - 4x VkImage (VK_FORMAT_R8G8B8A8_UNORM) hardware TMU bilinear sampling (CLAMP_TO_EDGE, SampleLevel 0).
// - FP16 Tiny MLP (16 -> W -> W -> 7, W in {16, 32, 64}) compiled with -DMLP_W=<16|32|64>.

#include "common_ggx.slang"

#ifndef MLP_W
#define MLP_W 32
#endif

struct MultiScaleMeta {
    uint mlp_hidden_dim;
    uint pad0;
    uint pad1;
    uint pad2;
    float4 unorm_scale[4]; // 4 levels x 4 RGBA channels
    float4 unorm_bias[4];
};

[[vk::push_constant]] ConstantBuffer<FacetPushConstants> pc;
[[vk::binding(0, 0)]] ConstantBuffer<MultiScaleMeta> meta;
[[vk::binding(1, 0)]] SamplerState linClampSampler;
[[vk::binding(2, 0)]] Texture2D<float4> gridLv0;
[[vk::binding(3, 0)]] Texture2D<float4> gridLv1;
[[vk::binding(4, 0)]] Texture2D<float4> gridLv2;
[[vk::binding(5, 0)]] Texture2D<float4> gridLv3;
[[vk::binding(6, 0)]] ByteAddressBuffer decBuf;

DecodedPBR decode_multiscale_scalar(float2 uv) {
    float4 f0 = gridLv0.SampleLevel(linClampSampler, uv, 0.0f) * meta.unorm_scale[0] + meta.unorm_bias[0];
    float4 f1 = gridLv1.SampleLevel(linClampSampler, uv, 0.0f) * meta.unorm_scale[1] + meta.unorm_bias[1];
    float4 f2 = gridLv2.SampleLevel(linClampSampler, uv, 0.0f) * meta.unorm_scale[2] + meta.unorm_bias[2];
    float4 f3 = gridLv3.SampleLevel(linClampSampler, uv, 0.0f) * meta.unorm_scale[3] + meta.unorm_bias[3];

    float16_t inp[16];
    inp[0]  = float16_t(f0.x); inp[1]  = float16_t(f0.y); inp[2]  = float16_t(f0.z); inp[3]  = float16_t(f0.w);
    inp[4]  = float16_t(f1.x); inp[5]  = float16_t(f1.y); inp[6]  = float16_t(f1.z); inp[7]  = float16_t(f1.w);
    inp[8]  = float16_t(f2.x); inp[9]  = float16_t(f2.y); inp[10] = float16_t(f2.z); inp[11] = float16_t(f2.w);
    inp[12] = float16_t(f3.x); inp[13] = float16_t(f3.y); inp[14] = float16_t(f3.z); inp[15] = float16_t(f3.w);

    static const uint W = MLP_W;
    float16_t h1[W];
    float16_t h2[W];

    // Layer 0: 16 -> W (ReLU)
    uint w0_off = 0u;
    uint b0_off = W * 16u;
    [unroll]
    for (uint o = 0u; o < W; ++o) {
        float acc = load_f16_elem(decBuf, b0_off + o);
        uint row = w0_off + o * 16u;
        [unroll]
        for (uint i = 0u; i < 16u; ++i) {
            acc += load_f16_elem(decBuf, row + i) * float(inp[i]);
        }
        h1[o] = float16_t(max(acc, 0.0f));
    }

    // Layer 1: W -> W (ReLU)
    uint w1_off = b0_off + W;
    uint b1_off = w1_off + W * W;
    for (uint o = 0u; o < W; ++o) {
        float acc = load_f16_elem(decBuf, b1_off + o);
        uint row = w1_off + o * W;
        [unroll]
        for (uint i = 0u; i < W; ++i) {
            acc += load_f16_elem(decBuf, row + i) * float(h1[i]);
        }
        h2[o] = float16_t(max(acc, 0.0f));
    }

    // Layer 2: W -> 7 (linear)
    uint w2_off = b1_off + W;
    uint b2_off = w2_off + 7u * W;
    float out7[7];
    [unroll]
    for (uint o = 0u; o < 7u; ++o) {
        float acc = load_f16_elem(decBuf, b2_off + o);
        uint row = w2_off + o * W;
        [unroll]
        for (uint i = 0u; i < W; ++i) {
            acc += load_f16_elem(decBuf, row + i) * float(h2[i]);
        }
        out7[o] = acc;
    }

    return clamp_raw7(out7[0], out7[1], out7[2], out7[3], out7[4], out7[5], out7[6]);
}

[shader("fragment")]
RelitOutput fragRelit(float4 sv_pos : SV_Position) {
    float2 uv = sv_pos.xy / float2(float(pc.out_width), float(pc.out_height));
    DecodedPBR mat = decode_multiscale_scalar(uv);
    RelitOutput o;
    o.color = float4(shade_cook_torrance_ggx_fp32(mat, pc.view_dir.xyz, pc.light_dir.xyz, pc.irradiance.rgb), 1.0f);
    return o;
}

[shader("fragment")]
RawMRTOutput fragRaw(float4 sv_pos : SV_Position) {
    float2 uv = sv_pos.xy / float2(float(pc.out_width), float(pc.out_height));
    DecodedPBR mat = decode_multiscale_scalar(uv);
    RawMRTOutput o;
    o.rt0 = float4(mat.albedo_lin, mat.normal_xy.x);
    o.rt1 = float4(mat.normal_xy.y, mat.roughness, mat.metallic, 0.0f);
    return o;
}
