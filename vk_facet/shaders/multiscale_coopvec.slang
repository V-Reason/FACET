// Multi-Scale Grid + Tiny MLP VK_NV_cooperative_vector Fragment Shader (model_type=5, FR-14).
// - 4x VkImage (VK_FORMAT_R8G8B8A8_UNORM) hardware TMU bilinear sampling (CLAMP_TO_EDGE, SampleLevel 0).
// - Hardware Tensor Core CoopVec<half, N> Tiny MLP (16 -> W -> W -> OUT_PAD, W in {16,32,64}, OUT_PAD in {8,16}).
// - Output layer 7 -> OUT_PAD runtime 0-padding happens only in device converted buffer (never in .facet disk Iso-bpp).

#include "common_ggx.slang"

#ifndef MLP_W
#define MLP_W 32
#endif

#ifndef OUT_PAD
#define OUT_PAD 16
#endif

struct MultiScaleCoopVecMeta {
    uint mlp_hidden_dim;
    uint out_pad;
    uint w0_off;
    uint b0_off;
    uint w1_off;
    uint b1_off;
    uint w2_off;
    uint b2_off;
    float4 unorm_scale[4];
    float4 unorm_bias[4];
};

[[vk::push_constant]] ConstantBuffer<FacetPushConstants> pc;
[[vk::binding(0, 0)]] ConstantBuffer<MultiScaleCoopVecMeta> meta;
[[vk::binding(1, 0)]] SamplerState linClampSampler;
[[vk::binding(2, 0)]] Texture2D<float4> gridLv0;
[[vk::binding(3, 0)]] Texture2D<float4> gridLv1;
[[vk::binding(4, 0)]] Texture2D<float4> gridLv2;
[[vk::binding(5, 0)]] Texture2D<float4> gridLv3;
[[vk::binding(6, 0)]] ByteAddressBuffer coopBuf;

DecodedPBR decode_multiscale_coopvec(float2 uv) {
    float4 f0 = gridLv0.SampleLevel(linClampSampler, uv, 0.0f) * meta.unorm_scale[0] + meta.unorm_bias[0];
    float4 f1 = gridLv1.SampleLevel(linClampSampler, uv, 0.0f) * meta.unorm_scale[1] + meta.unorm_bias[1];
    float4 f2 = gridLv2.SampleLevel(linClampSampler, uv, 0.0f) * meta.unorm_scale[2] + meta.unorm_bias[2];
    float4 f3 = gridLv3.SampleLevel(linClampSampler, uv, 0.0f) * meta.unorm_scale[3] + meta.unorm_bias[3];

    CoopVec<half, 16> inp;
    inp[0]  = half(f0.x); inp[1]  = half(f0.y); inp[2]  = half(f0.z); inp[3]  = half(f0.w);
    inp[4]  = half(f1.x); inp[5]  = half(f1.y); inp[6]  = half(f1.z); inp[7]  = half(f1.w);
    inp[8]  = half(f2.x); inp[9]  = half(f2.y); inp[10] = half(f2.z); inp[11] = half(f2.w);
    inp[12] = half(f3.x); inp[13] = half(f3.y); inp[14] = half(f3.z); inp[15] = half(f3.w);

    CoopVec<half, MLP_W> h1 = coopVecMatMulAdd<half, MLP_W>(
        inp, CoopVecComponentType::Float16,
        coopBuf, meta.w0_off, CoopVecComponentType::Float16,
        coopBuf, meta.b0_off, CoopVecComponentType::Float16,
        CoopVecMatrixLayout::InferencingOptimal, false, 0u
    );
    h1 = max(h1, CoopVec<half, MLP_W>(half(0.0)));

    CoopVec<half, MLP_W> h2 = coopVecMatMulAdd<half, MLP_W>(
        h1, CoopVecComponentType::Float16,
        coopBuf, meta.w1_off, CoopVecComponentType::Float16,
        coopBuf, meta.b1_off, CoopVecComponentType::Float16,
        CoopVecMatrixLayout::InferencingOptimal, false, 0u
    );
    h2 = max(h2, CoopVec<half, MLP_W>(half(0.0)));

    CoopVec<half, OUT_PAD> outP = coopVecMatMulAdd<half, OUT_PAD>(
        h2, CoopVecComponentType::Float16,
        coopBuf, meta.w2_off, CoopVecComponentType::Float16,
        coopBuf, meta.b2_off, CoopVecComponentType::Float16,
        CoopVecMatrixLayout::InferencingOptimal, false, 0u
    );

    return clamp_raw7(
        float(outP[0]), float(outP[1]), float(outP[2]),
        float(outP[3]), float(outP[4]), float(outP[5]), float(outP[6])
    );
}

[shader("fragment")]
RelitOutput fragRelit(float4 sv_pos : SV_Position) {
    float2 uv = sv_pos.xy / float2(float(pc.out_width), float(pc.out_height));
    DecodedPBR mat = decode_multiscale_coopvec(uv);
    RelitOutput o;
    o.color = float4(shade_cook_torrance_ggx_fp32(mat, pc.view_dir.xyz, pc.light_dir.xyz, pc.irradiance.rgb), 1.0f);
    return o;
}

[shader("fragment")]
RawMRTOutput fragRaw(float4 sv_pos : SV_Position) {
    float2 uv = sv_pos.xy / float2(float(pc.out_width), float(pc.out_height));
    DecodedPBR mat = decode_multiscale_coopvec(uv);
    RawMRTOutput o;
    o.rt0 = float4(mat.albedo_lin, mat.normal_xy.x);
    o.rt1 = float4(mat.normal_xy.y, mat.roughness, mat.metallic, 0.0f);
    return o;
}
