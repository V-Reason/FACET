#pragma once

#include "facet_loader.hpp"
#include "vk_context.hpp"

#include <cstdint>

namespace facet {

struct ConvertedTinyMLP {
    AllocatedBuffer device_buffer{};
    uint32_t mlp_hidden_dim = 32;
    uint32_t out_pad = 8; // 8 or 16 (runtime 0-padding for 7-ch output, never in .facet disk bytes)
    uint32_t w0_off = 0;
    uint32_t b0_off = 0;
    uint32_t w1_off = 0;
    uint32_t b1_off = 0;
    uint32_t w2_off = 0;
    uint32_t b2_off = 0;
    size_t raw_decoder_bytes = 0;
    size_t converted_total_bytes = 0;
    int64_t coopvec_extra_bytes = 0;
};

// Convert row-major FP16 TinyMLP (16 -> W -> W -> 7) into hardware-optimal InferencingOptimal layout
// on GPU via vkCmdConvertCooperativeVectorMatrixNV, with runtime 7 -> 8/16 zero-padding (FR-14).
ConvertedTinyMLP convert_tinymlp_for_coopvec(const VulkanContext& ctx, const FacetAsset& asset);

}  // namespace facet
