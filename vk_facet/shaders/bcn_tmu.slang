// Hardware BCn-Mip TMU Fragment Shader (FR-12, DR-05, ADR-002).
// - albedoTex: VK_FORMAT_BC7_SRGB_BLOCK (hardware sRGB -> Linear decode on sample)
// - normalTex: VK_FORMAT_BC5_UNORM_BLOCK (normal_xy = rg * 2.0 - 1.0)
// - roughTex:  VK_FORMAT_BC4_UNORM_BLOCK (r)
// - metalTex:  VK_FORMAT_BC4_UNORM_BLOCK (r)
// Sampler locked to VK_FILTER_LINEAR + VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE + SampleLevel(0).

#include "common_ggx.slang"

[[vk::push_constant]] ConstantBuffer<FacetPushConstants> pc;
[[vk::binding(0, 0)]] SamplerState linClampSampler;
[[vk::binding(1, 0)]] Texture2D<float4> albedoTex;
[[vk::binding(2, 0)]] Texture2D<float4> normalTex;
[[vk::binding(3, 0)]] Texture2D<float4> roughTex;
[[vk::binding(4, 0)]] Texture2D<float4> metalTex;

DecodedPBR decode_bcn(float2 uv) {
    float3 alb = albedoTex.SampleLevel(linClampSampler, uv, 0.0f).rgb;
    float2 nxy = normalTex.SampleLevel(linClampSampler, uv, 0.0f).rg * 2.0f - 1.0f;
    float rgh  = roughTex.SampleLevel(linClampSampler, uv, 0.0f).r;
    float met  = metalTex.SampleLevel(linClampSampler, uv, 0.0f).r;
    return clamp_raw7(alb.r, alb.g, alb.b, nxy.x, nxy.y, rgh, met);
}

[shader("fragment")]
RelitOutput fragRelit(float4 sv_pos : SV_Position) {
    float2 uv = sv_pos.xy / float2(float(pc.out_width), float(pc.out_height));
    DecodedPBR mat = decode_bcn(uv);
    RelitOutput o;
    o.color = float4(shade_cook_torrance_ggx_fp32(mat, pc.view_dir.xyz, pc.light_dir.xyz, pc.irradiance.rgb), 1.0f);
    return o;
}

[shader("fragment")]
RawMRTOutput fragRaw(float4 sv_pos : SV_Position) {
    float2 uv = sv_pos.xy / float2(float(pc.out_width), float(pc.out_height));
    DecodedPBR mat = decode_bcn(uv);
    RawMRTOutput o;
    o.rt0 = float4(mat.albedo_lin, mat.normal_xy.x);
    o.rt1 = float4(mat.normal_xy.y, mat.roughness, mat.metallic, 0.0f);
    return o;
}
