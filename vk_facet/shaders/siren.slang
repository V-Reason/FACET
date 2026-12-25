// SIREN Fragment Shader (model_type=2, P0, FR-02, FR-13, LLD v1.2).
// - Input x = uv * 2.0 - 1.0 in [-1, 1]^2.
// - 4 hidden layers use pre-fused FP16 weights (omega_0 * W, omega_0 * b) directly: sin(W_fused * h + b_fused).
// - Output layer is linear (7 channels).

#include "common_ggx.slang"

struct GlobalMLPMeta {
    uint in_dim;
    uint hidden_dim;
    uint num_hidden;
    uint out_dim;
    uint extra0; // nominal omega_0=30 (already fused in .facet weights)
    uint pad0;
    uint pad1;
    uint pad2;
};

[[vk::push_constant]] ConstantBuffer<FacetPushConstants> pc;
[[vk::binding(0, 0)]] ConstantBuffer<GlobalMLPMeta> meta;
[[vk::binding(1, 0)]] ByteAddressBuffer decBuf;

static const uint MAX_MLP_W = 512u;

DecodedPBR decode_siren(float2 uv) {
    uint W = meta.hidden_dim;
    float2 x = uv * 2.0f - 1.0f;

    float16_t bufA[MAX_MLP_W];
    float16_t bufB[MAX_MLP_W];
    for (uint i = 0u; i < W; ++i) {
        bufB[i] = float16_t(0.0);
    }

    // Layer 0: 2 -> W (sin, pre-fused omega_0)
    uint w_off = 0u;
    uint b_off = W * 2u;
    for (uint o = 0u; o < W; ++o) {
        uint word = decBuf.Load((w_off + o * 2u) << 1);
        float acc = load_f16_elem(decBuf, b_off + o)
                  + f16tof32(word & 0xFFFFu) * x.x
                  + f16tof32(word >> 16) * x.y;
        bufA[o] = float16_t(sin(acc));
    }
    uint cursor = b_off + W;

    // Hidden layers 1..3: W -> W (sin, pre-fused omega_0) — inlined paired 32-bit loads
    for (uint lv = 1u; lv < meta.num_hidden; ++lv) {
        w_off = cursor;
        b_off = w_off + W * W;
        bool readA = ((lv & 1u) != 0u);
        for (uint o = 0u; o < W; ++o) {
            float acc = load_f16_elem(decBuf, b_off + o);
            uint row_elem = w_off + o * W;
            uint i = 0u;
            if ((row_elem & 1u) != 0u) {
                acc += load_f16_elem(decBuf, row_elem) * float(readA ? bufA[0] : bufB[0]);
                i = 1u;
            }
            uint byte_off = ((row_elem + i) >> 1) << 2;
            if (readA) {
                for (; i + 1u < W; i += 2u) {
                    uint word = decBuf.Load(byte_off);
                    byte_off += 4u;
                    acc += f16tof32(word & 0xFFFFu) * float(bufA[i]) + f16tof32(word >> 16) * float(bufA[i + 1u]);
                }
                if (i < W) acc += load_f16_elem(decBuf, row_elem + i) * float(bufA[i]);
                bufB[o] = float16_t(sin(acc));
            } else {
                for (; i + 1u < W; i += 2u) {
                    uint word = decBuf.Load(byte_off);
                    byte_off += 4u;
                    acc += f16tof32(word & 0xFFFFu) * float(bufB[i]) + f16tof32(word >> 16) * float(bufB[i + 1u]);
                }
                if (i < W) acc += load_f16_elem(decBuf, row_elem + i) * float(bufB[i]);
                bufA[o] = float16_t(sin(acc));
            }
        }
        cursor = b_off + W;
    }

    // Output layer: W -> 7 (linear)
    bool finalReadB = ((meta.num_hidden & 1u) == 0u);
    w_off = cursor;
    b_off = w_off + 7u * W;
    float out7[7];
    [unroll]
    for (uint o = 0u; o < 7u; ++o) {
        float acc = load_f16_elem(decBuf, b_off + o);
        uint row_elem = w_off + o * W;
        uint i = 0u;
        if ((row_elem & 1u) != 0u) {
            acc += load_f16_elem(decBuf, row_elem) * float(finalReadB ? bufB[0] : bufA[0]);
            i = 1u;
        }
        uint byte_off = ((row_elem + i) >> 1) << 2;
        if (finalReadB) {
            for (; i + 1u < W; i += 2u) {
                uint word = decBuf.Load(byte_off);
                byte_off += 4u;
                acc += f16tof32(word & 0xFFFFu) * float(bufB[i]) + f16tof32(word >> 16) * float(bufB[i + 1u]);
            }
            if (i < W) acc += load_f16_elem(decBuf, row_elem + i) * float(bufB[i]);
        } else {
            for (; i + 1u < W; i += 2u) {
                uint word = decBuf.Load(byte_off);
                byte_off += 4u;
                acc += f16tof32(word & 0xFFFFu) * float(bufA[i]) + f16tof32(word >> 16) * float(bufA[i + 1u]);
            }
            if (i < W) acc += load_f16_elem(decBuf, row_elem + i) * float(bufA[i]);
        }
        out7[o] = acc;
    }

    return clamp_raw7(out7[0], out7[1], out7[2], out7[3], out7[4], out7[5], out7[6]);
}

[shader("fragment")]
RelitOutput fragRelit(float4 sv_pos : SV_Position) {
    float2 uv = sv_pos.xy / float2(float(pc.out_width), float(pc.out_height));
    DecodedPBR mat = decode_siren(uv);
    RelitOutput o;
    o.color = float4(shade_cook_torrance_ggx_fp32(mat, pc.view_dir.xyz, pc.light_dir.xyz, pc.irradiance.rgb), 1.0f);
    return o;
}

[shader("fragment")]
RawMRTOutput fragRaw(float4 sv_pos : SV_Position) {
    float2 uv = sv_pos.xy / float2(float(pc.out_width), float(pc.out_height));
    DecodedPBR mat = decode_siren(uv);
    RawMRTOutput o;
    o.rt0 = float4(mat.albedo_lin, mat.normal_xy.x);
    o.rt1 = float4(mat.normal_xy.y, mat.roughness, mat.metallic, 0.0f);
    return o;
}
