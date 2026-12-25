// Multi-Res HashGrid + Tiny MLP VK_NV_cooperative_vector Fragment Shader (model_type=6, P1, FR-05, FR-14).
// - 8-level SSBO vertex-lattice 4-tap bilinear with unsigned 32-bit prime hash (2654435761u).
// - Hardware Tensor Core CoopVec<half, N> Tiny MLP (16 -> 32 -> 32 -> OUT_PAD).

#include "common_ggx.slang"

#ifndef MLP_W
#define MLP_W 32
#endif

#ifndef OUT_PAD
#define OUT_PAD 16
#endif

struct HashGridCoopVecMeta {
    uint max_table_size;
    uint hash_prime;
    uint mlp_hidden_dim;
    uint out_pad;
    uint w0_off;
    uint b0_off;
    uint w1_off;
    uint b1_off;
    uint w2_off;
    uint b2_off;
    uint pad0;
    uint pad1;
    uint4 level_res[2];
    uint4 level_byte_off[2];
    float4 unorm_scale[4];
    float4 unorm_bias[4];
};

[[vk::push_constant]] ConstantBuffer<FacetPushConstants> pc;
[[vk::binding(0, 0)]] ConstantBuffer<HashGridCoopVecMeta> meta;
[[vk::binding(1, 0)]] ByteAddressBuffer gridBuf;
[[vk::binding(2, 0)]] ByteAddressBuffer coopBuf;

uint get_level_res(uint lv) { return meta.level_res[lv >> 2][lv & 3u]; }
uint get_level_off(uint lv) { return meta.level_byte_off[lv >> 2][lv & 3u]; }
float get_scale(uint idx)   { return meta.unorm_scale[idx >> 2][idx & 3u]; }
float get_bias(uint idx)    { return meta.unorm_bias[idx >> 2][idx & 3u]; }

uint hash_index(uint x, uint y, uint G, uint T, uint prime) {
    if (G * G <= T) {
        return y * G + x;
    }
    return ((x ^ (y * prime)) % T);
}

DecodedPBR decode_hashgrid_coopvec(float2 uv) {
    uint T = meta.max_table_size;
    uint prime = meta.hash_prime;

    CoopVec<half, 16> inp;
    [unroll]
    for (uint lv = 0u; lv < 8u; ++lv) {
        uint G = get_level_res(lv);
        uint base_off = get_level_off(lv);

        float2 p = uv * float(G - 1u);
        uint x0 = min(uint(floor(p.x)), G - 1u);
        uint y0 = min(uint(floor(p.y)), G - 1u);
        uint x1 = min(x0 + 1u, G - 1u);
        uint y1 = min(y0 + 1u, G - 1u);
        float fx = p.x - float(x0);
        float fy = p.y - float(y0);

        float w00 = (1.0f - fx) * (1.0f - fy);
        float w10 = fx * (1.0f - fy);
        float w01 = (1.0f - fx) * fy;
        float w11 = fx * fy;

        uint b00 = base_off + hash_index(x0, y0, G, T, prime) * 2u;
        uint b10 = base_off + hash_index(x1, y0, G, T, prime) * 2u;
        uint b01 = base_off + hash_index(x0, y1, G, T, prime) * 2u;
        uint b11 = base_off + hash_index(x1, y1, G, T, prime) * 2u;

        [unroll]
        for (uint c = 0u; c < 2u; ++c) {
            float u_val = w00 * load_u8_unorm(gridBuf, b00 + c)
                        + w10 * load_u8_unorm(gridBuf, b10 + c)
                        + w01 * load_u8_unorm(gridBuf, b01 + c)
                        + w11 * load_u8_unorm(gridBuf, b11 + c);
            uint fidx = lv * 2u + c;
            inp[fidx] = half(u_val * get_scale(fidx) + get_bias(fidx));
        }
    }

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
    DecodedPBR mat = decode_hashgrid_coopvec(uv);
    RelitOutput o;
    o.color = float4(shade_cook_torrance_ggx_fp32(mat, pc.view_dir.xyz, pc.light_dir.xyz, pc.irradiance.rgb), 1.0f);
    return o;
}

[shader("fragment")]
RawMRTOutput fragRaw(float4 sv_pos : SV_Position) {
    float2 uv = sv_pos.xy / float2(float(pc.out_width), float(pc.out_height));
    DecodedPBR mat = decode_hashgrid_coopvec(uv);
    RawMRTOutput o;
    o.rt0 = float4(mat.albedo_lin, mat.normal_xy.x);
    o.rt1 = float4(mat.normal_xy.y, mat.roughness, mat.metallic, 0.0f);
    return o;
}
