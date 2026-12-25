// Fourier-MLP Fragment Shader (model_type=1, P0, FR-02, FR-13, LLD v1.2).
// - Positional encoding: [u, v, sin(2^k pi u), cos(2^k pi u), sin(2^k pi v), cos(2^k pi v)]_{k=0..9} (d_in=42).
// - 4 hidden ReLU layers + linear 7-channel output, FP16 weights in Device-Local SSBO.

#include "common_ggx.slang"

struct GlobalMLPMeta {
    uint in_dim;
    uint hidden_dim;
    uint num_hidden;
    uint out_dim;
    uint extra0; // num_freqs = 10
    uint pad0;
    uint pad1;
    uint pad2;
};

[[vk::push_constant]] ConstantBuffer<FacetPushConstants> pc;
[[vk::binding(0, 0)]] ConstantBuffer<GlobalMLPMeta> meta;
[[vk::binding(1, 0)]] ByteAddressBuffer decBuf;

static const uint MAX_MLP_W = 512u;

DecodedPBR decode_fourier_mlp(float2 uv) {
    uint W = meta.hidden_dim;

    // Positional encoding (42 dims) strictly matching py_facet/models/fourier_mlp.py
    float enc[42];
    enc[0] = uv.x;
    enc[1] = uv.y;
    float freq = FACET_PI;
    [unroll]
    for (uint k = 0u; k < 10u; ++k) {
        float au = uv.x * freq;
        float av = uv.y * freq;
        enc[2u + k * 4u + 0u] = sin(au);
        enc[2u + k * 4u + 1u] = cos(au);
        enc[2u + k * 4u + 2u] = sin(av);
        enc[2u + k * 4u + 3u] = cos(av);
        freq *= 2.0f;
    }

    float16_t bufA[MAX_MLP_W];
    float16_t bufB[MAX_MLP_W];
    for (uint i = 0u; i < W; ++i) {
        bufB[i] = float16_t(0.0);
    }

    // Layer 0: 42 -> W (ReLU) — inlined paired 32-bit loads (42 is even)
    uint w_off = 0u;
    uint b_off = W * 42u;
    for (uint o = 0u; o < W; ++o) {
        float acc = load_f16_elem(decBuf, b_off + o);
        uint byte_off = (w_off + o * 42u) << 1;
        [unroll]
        for (uint i = 0u; i < 42u; i += 2u) {
            uint word = decBuf.Load(byte_off);
            byte_off += 4u;
            acc += f16tof32(word & 0xFFFFu) * enc[i] + f16tof32(word >> 16) * enc[i + 1u];
        }
        bufA[o] = float16_t(max(acc, 0.0f));
    }
    uint cursor = b_off + W;

    // Hidden layers 1..3: W -> W (ReLU) — inlined paired 32-bit loads (zero array copy)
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
                bufB[o] = float16_t(max(acc, 0.0f));
            } else {
                for (; i + 1u < W; i += 2u) {
                    uint word = decBuf.Load(byte_off);
                    byte_off += 4u;
                    acc += f16tof32(word & 0xFFFFu) * float(bufB[i]) + f16tof32(word >> 16) * float(bufB[i + 1u]);
                }
                if (i < W) acc += load_f16_elem(decBuf, row_elem + i) * float(bufB[i]);
                bufA[o] = float16_t(max(acc, 0.0f));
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
    DecodedPBR mat = decode_fourier_mlp(uv);
    RelitOutput o;
    o.color = float4(shade_cook_torrance_ggx_fp32(mat, pc.view_dir.xyz, pc.light_dir.xyz, pc.irradiance.rgb), 1.0f);
    return o;
}

[shader("fragment")]
RawMRTOutput fragRaw(float4 sv_pos : SV_Position) {
    float2 uv = sv_pos.xy / float2(float(pc.out_width), float(pc.out_height));
    DecodedPBR mat = decode_fourier_mlp(uv);
    RawMRTOutput o;
    o.rt0 = float4(mat.albedo_lin, mat.normal_xy.x);
    o.rt1 = float4(mat.normal_xy.y, mat.roughness, mat.metallic, 0.0f);
    return o;
}
