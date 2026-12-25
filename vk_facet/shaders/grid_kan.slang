// Grid-KAN Fragment Shader (model_type=4, P0, FR-03, FR-13, LLD v1.2).
// - G x G x 12 UINT8 UNORM SSBO grid with exact align_corners=False border-clamped bilinear interpolation.
// - 2-layer 1D uniform cubic B-spline KAN (12 -> 12 -> 7, 8 knots = 5 segments, FP32 tanh + basis, SiLU residual).

#include "common_ggx.slang"

struct GridKANMeta {
    uint grid_res;
    uint pad0;
    uint pad1;
    uint pad2;
    float4 unorm_scale[3]; // 12 floats
    float4 unorm_bias[3];  // 12 floats
};

[[vk::push_constant]] ConstantBuffer<FacetPushConstants> pc;
[[vk::binding(0, 0)]] ConstantBuffer<GridKANMeta> meta;
[[vk::binding(1, 0)]] ByteAddressBuffer gridBuf;
[[vk::binding(2, 0)]] ByteAddressBuffer decBuf;

float get_scale(uint c) {
    return meta.unorm_scale[c >> 2][c & 3u];
}

float get_bias(uint c) {
    return meta.unorm_bias[c >> 2][c & 3u];
}

// Decoder layout (FP16 element indices):
// Layer 1 (12 -> 12): knots[12*12*8 = 1152], w_base[12*12 = 144], bias[12] => total 1308 elems
// Layer 2 (12 -> 7):  knots[7*12*8  = 672],  w_base[7*12  = 84],  bias[7]  => total 763 elems
static const uint KAN1_KNOTS_OFF = 0u;
static const uint KAN1_WBASE_OFF = 1152u;
static const uint KAN1_BIAS_OFF  = 1296u;
static const uint KAN2_KNOTS_OFF = 1308u;
static const uint KAN2_WBASE_OFF = 1980u;
static const uint KAN2_BIAS_OFF  = 2064u;

void eval_bspline_basis(float z, out int k, out float b0, out float b1, out float b2, out float b3) {
    float s = clamp((z + 1.0f) * 2.5f, 0.0f, 4.99999f);
    k = int(floor(s));
    float t = s - float(k);
    float om = 1.0f - t;
    float t2 = t * t;
    float t3 = t2 * t;
    b0 = (om * om * om) * (1.0f / 6.0f);
    b1 = (3.0f * t3 - 6.0f * t2 + 4.0f) * (1.0f / 6.0f);
    b2 = (-3.0f * t3 + 3.0f * t2 + 3.0f * t + 1.0f) * (1.0f / 6.0f);
    b3 = t3 * (1.0f / 6.0f);
}

DecodedPBR decode_grid_kan(float2 uv) {
    int G = int(meta.grid_res);
    // Exact PyTorch F.grid_sample(..., mode="bilinear", padding_mode="border", align_corners=False)
    float2 p = uv * float(G) - 0.5f;
    float2 fl = floor(p);
    int x0 = clamp(int(fl.x), 0, G - 1);
    int y0 = clamp(int(fl.y), 0, G - 1);
    int x1 = clamp(int(fl.x) + 1, 0, G - 1);
    int y1 = clamp(int(fl.y) + 1, 0, G - 1);
    float fx = clamp(p.x - fl.x, 0.0f, 1.0f);
    float fy = clamp(p.y - fl.y, 0.0f, 1.0f);

    float w00 = (1.0f - fx) * (1.0f - fy);
    float w10 = fx * (1.0f - fy);
    float w01 = (1.0f - fx) * fy;
    float w11 = fx * fy;

    uint base00 = uint(y0 * G + x0) * 12u;
    uint base10 = uint(y0 * G + x1) * 12u;
    uint base01 = uint(y1 * G + x0) * 12u;
    uint base11 = uint(y1 * G + x1) * 12u;

    float feat[12];
    [unroll]
    for (uint c = 0u; c < 12u; ++c) {
        float u_val = w00 * load_u8_unorm(gridBuf, base00 + c)
                    + w10 * load_u8_unorm(gridBuf, base10 + c)
                    + w01 * load_u8_unorm(gridBuf, base01 + c)
                    + w11 * load_u8_unorm(gridBuf, base11 + c);
        feat[c] = u_val * get_scale(c) + get_bias(c);
    }

    // Layer 1: 12 -> 12
    int k1[12];
    float b0_1[12], b1_1[12], b2_1[12], b3_1[12], silu1[12];
    [unroll]
    for (uint i = 0u; i < 12u; ++i) {
        float z = tanh(feat[i]);
        eval_bspline_basis(z, k1[i], b0_1[i], b1_1[i], b2_1[i], b3_1[i]);
        silu1[i] = z / (1.0f + exp(-z));
    }

    float h1[12];
    [unroll]
    for (uint o = 0u; o < 12u; ++o) {
        float acc = load_f16_elem(decBuf, KAN1_BIAS_OFF + o);
        uint row_k = KAN1_KNOTS_OFF + o * 96u;
        uint row_w = KAN1_WBASE_OFF + o * 12u;
        [unroll]
        for (uint i = 0u; i < 12u; ++i) {
            uint e_off = row_k + i * 8u + uint(k1[i]);
            float c0 = load_f16_elem(decBuf, e_off + 0u);
            float c1 = load_f16_elem(decBuf, e_off + 1u);
            float c2 = load_f16_elem(decBuf, e_off + 2u);
            float c3 = load_f16_elem(decBuf, e_off + 3u);
            float wb = load_f16_elem(decBuf, row_w + i);
            acc += (b0_1[i] * c0 + b1_1[i] * c1 + b2_1[i] * c2 + b3_1[i] * c3) + wb * silu1[i];
        }
        h1[o] = acc;
    }

    // Layer 2: 12 -> 7
    int k2[12];
    float b0_2[12], b1_2[12], b2_2[12], b3_2[12], silu2[12];
    [unroll]
    for (uint i = 0u; i < 12u; ++i) {
        float z = tanh(h1[i]);
        eval_bspline_basis(z, k2[i], b0_2[i], b1_2[i], b2_2[i], b3_2[i]);
        silu2[i] = z / (1.0f + exp(-z));
    }

    float out7[7];
    [unroll]
    for (uint o = 0u; o < 7u; ++o) {
        float acc = load_f16_elem(decBuf, KAN2_BIAS_OFF + o);
        uint row_k = KAN2_KNOTS_OFF + o * 96u;
        uint row_w = KAN2_WBASE_OFF + o * 12u;
        [unroll]
        for (uint i = 0u; i < 12u; ++i) {
            uint e_off = row_k + i * 8u + uint(k2[i]);
            float c0 = load_f16_elem(decBuf, e_off + 0u);
            float c1 = load_f16_elem(decBuf, e_off + 1u);
            float c2 = load_f16_elem(decBuf, e_off + 2u);
            float c3 = load_f16_elem(decBuf, e_off + 3u);
            float wb = load_f16_elem(decBuf, row_w + i);
            acc += (b0_2[i] * c0 + b1_2[i] * c1 + b2_2[i] * c2 + b3_2[i] * c3) + wb * silu2[i];
        }
        out7[o] = acc;
    }

    return clamp_raw7(out7[0], out7[1], out7[2], out7[3], out7[4], out7[5], out7[6]);
}

[shader("fragment")]
RelitOutput fragRelit(float4 sv_pos : SV_Position) {
    float2 uv = sv_pos.xy / float2(float(pc.out_width), float(pc.out_height));
    DecodedPBR mat = decode_grid_kan(uv);
    RelitOutput o;
    o.color = float4(shade_cook_torrance_ggx_fp32(mat, pc.view_dir.xyz, pc.light_dir.xyz, pc.irradiance.rgb), 1.0f);
    return o;
}

[shader("fragment")]
RawMRTOutput fragRaw(float4 sv_pos : SV_Position) {
    float2 uv = sv_pos.xy / float2(float(pc.out_width), float(pc.out_height));
    DecodedPBR mat = decode_grid_kan(uv);
    RawMRTOutput o;
    o.rt0 = float4(mat.albedo_lin, mat.normal_xy.x);
    o.rt1 = float4(mat.normal_xy.y, mat.roughness, mat.metallic, 0.0f);
    return o;
}
