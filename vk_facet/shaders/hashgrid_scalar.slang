// Multi-Res HashGrid + Tiny MLP Scalar FP16 Fragment Shader (model_type=6, P1, FR-05, FR-13).
// - 8 geometric levels [16, 29, 53, 95, 172, 312, 565, 1024], 2 UINT8 UNORM channels/level (16 dims total).
// - Vertex-lattice 4-tap bilinear in Device-Local SSBO, bit-exact unsigned 32-bit prime hash (2654435761u).
// - Identical FP16 Tiny MLP (16 -> 32 -> 32 -> 7).

#include "common_ggx.slang"

#ifndef MLP_W
#define MLP_W 32
#endif

struct HashGridMeta {
    uint max_table_size;
    uint hash_prime;
    uint mlp_hidden_dim;
    uint pad0;
    uint4 level_res[2];     // 8 level resolutions G_0..G_7
    uint4 level_byte_off[2];// 8 level starting byte offsets inside gridBuf
    float4 unorm_scale[4];  // 16 floats (level * 2 + ch)
    float4 unorm_bias[4];   // 16 floats
};

[[vk::push_constant]] ConstantBuffer<FacetPushConstants> pc;
[[vk::binding(0, 0)]] ConstantBuffer<HashGridMeta> meta;
[[vk::binding(1, 0)]] ByteAddressBuffer gridBuf;
[[vk::binding(2, 0)]] ByteAddressBuffer decBuf;

uint get_level_res(uint lv) {
    return meta.level_res[lv >> 2][lv & 3u];
}

uint get_level_off(uint lv) {
    return meta.level_byte_off[lv >> 2][lv & 3u];
}

float get_scale(uint idx) {
    return meta.unorm_scale[idx >> 2][idx & 3u];
}

float get_bias(uint idx) {
    return meta.unorm_bias[idx >> 2][idx & 3u];
}

uint hash_index(uint x, uint y, uint G, uint T, uint prime) {
    if (G * G <= T) {
        return y * G + x;
    }
    return ((x ^ (y * prime)) % T);
}

DecodedPBR decode_hashgrid_scalar(float2 uv) {
    uint T = meta.max_table_size;
    uint prime = meta.hash_prime;

    float16_t inp[16];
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
            inp[fidx] = float16_t(u_val * get_scale(fidx) + get_bias(fidx));
        }
    }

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
    DecodedPBR mat = decode_hashgrid_scalar(uv);
    RelitOutput o;
    o.color = float4(shade_cook_torrance_ggx_fp32(mat, pc.view_dir.xyz, pc.light_dir.xyz, pc.irradiance.rgb), 1.0f);
    return o;
}

[shader("fragment")]
RawMRTOutput fragRaw(float4 sv_pos : SV_Position) {
    float2 uv = sv_pos.xy / float2(float(pc.out_width), float(pc.out_height));
    DecodedPBR mat = decode_hashgrid_scalar(uv);
    RawMRTOutput o;
    o.rt0 = float4(mat.albedo_lin, mat.normal_xy.x);
    o.rt1 = float4(mat.normal_xy.y, mat.roughness, mat.metallic, 0.0f);
    return o;
}
