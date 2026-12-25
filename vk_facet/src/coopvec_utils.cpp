#include "coopvec_utils.hpp"

#include <cstring>
#include <stdexcept>
#include <vector>

namespace facet {

namespace {

inline size_t align64(size_t n) {
    return (n + 63u) & ~size_t(63u);
}

bool query_optimal_matrix_size(
    const VulkanContext& ctx,
    uint32_t rows,
    uint32_t cols,
    size_t& out_dst_size
) {
    VkConvertCooperativeVectorMatrixInfoNV info{};
    info.sType = VK_STRUCTURE_TYPE_CONVERT_COOPERATIVE_VECTOR_MATRIX_INFO_NV;
    info.srcSize = static_cast<size_t>(rows) * cols * sizeof(uint16_t);
    info.srcData.hostAddress = nullptr;
    out_dst_size = 0;
    info.pDstSize = &out_dst_size;
    info.dstData.hostAddress = nullptr;
    info.srcComponentType = VK_COMPONENT_TYPE_FLOAT16_KHR;
    info.dstComponentType = VK_COMPONENT_TYPE_FLOAT16_KHR;
    info.numRows = rows;
    info.numColumns = cols;
    info.srcLayout = VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_ROW_MAJOR_NV;
    info.srcStride = static_cast<size_t>(cols) * sizeof(uint16_t);
    info.dstLayout = VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_INFERENCING_OPTIMAL_NV;
    info.dstStride = 0;

    VkResult r = ctx.pfnConvertCooperativeVectorMatrixNV(ctx.device, &info);
    return (r == VK_SUCCESS && out_dst_size > 0);
}

}  // namespace

ConvertedTinyMLP convert_tinymlp_for_coopvec(const VulkanContext& ctx, const FacetAsset& asset) {
    if (!ctx.coopvec.feature_enabled || !ctx.coopvec.fragment_stage_supported ||
        !ctx.coopvec.fp16_inference_supported ||
        !ctx.pfnConvertCooperativeVectorMatrixNV || !ctx.pfnCmdConvertCooperativeVectorMatrixNV) {
        throw std::runtime_error(
            "[NFR-04] VK_NV_cooperative_vector FP16 fragment support is unavailable; refusing silent fallback to scalar."
        );
    }

    const uint32_t in_dim = asset.meta.mlp_in_dim;      // 16
    const uint32_t W      = asset.meta.mlp_hidden_dim;  // 16, 32, or 64
    const uint32_t out7   = asset.meta.mlp_out_dim;     // 7
    if (in_dim != 16u || asset.meta.mlp_num_hidden != 2u || out7 != 7u) {
        throw std::runtime_error("[COOPVEC_ERROR] Expected TinyMLP (16 -> W -> W -> 7) for CoopVec conversion.");
    }
    if (W != 16u && W != 32u && W != 64u) {
        throw std::runtime_error("[COOPVEC_ERROR] Unsupported TinyMLP width W=" + std::to_string(W));
    }

    const size_t w0_src_bytes = static_cast<size_t>(W) * 16u * 2u;
    const size_t b0_src_bytes = static_cast<size_t>(W) * 2u;
    const size_t w1_src_bytes = static_cast<size_t>(W) * W * 2u;
    const size_t b1_src_bytes = static_cast<size_t>(W) * 2u;
    const size_t w2_src_bytes = static_cast<size_t>(7u) * W * 2u;
    const size_t b2_src_bytes = static_cast<size_t>(7u) * 2u;
    const size_t expected_raw = w0_src_bytes + b0_src_bytes + w1_src_bytes + b1_src_bytes + w2_src_bytes + b2_src_bytes;
    if (asset.decoder_bytes.size() != expected_raw) {
        throw std::runtime_error("[COOPVEC_ERROR] Decoder byte size does not match TinyMLP layout.");
    }

    // Probe minimal hardware-supported output padding: prefer 8, fall back to 16
    size_t w0_dst_sz = 0, w1_dst_sz = 0, w2_dst_sz = 0;
    if (!query_optimal_matrix_size(ctx, W, 16u, w0_dst_sz) ||
        !query_optimal_matrix_size(ctx, W, W, w1_dst_sz)) {
        throw std::runtime_error("[COOPVEC_ERROR] Driver rejected FP16 InferencingOptimal query for hidden layers.");
    }

    uint32_t out_pad = 8u;
    if (!query_optimal_matrix_size(ctx, 8u, W, w2_dst_sz)) {
        out_pad = 16u;
        if (!query_optimal_matrix_size(ctx, 16u, W, w2_dst_sz)) {
            throw std::runtime_error("[COOPVEC_ERROR] Driver rejected both out_pad=8 and out_pad=16 for output layer.");
        }
    }

    // Extract raw sections and runtime zero-pad output layer [7, W] -> [out_pad, W] and bias [7] -> [out_pad]
    const uint8_t* ptr = asset.decoder_bytes.data();
    const uint8_t* w0_ptr = ptr; ptr += w0_src_bytes;
    const uint8_t* b0_ptr = ptr; ptr += b0_src_bytes;
    const uint8_t* w1_ptr = ptr; ptr += w1_src_bytes;
    const uint8_t* b1_ptr = ptr; ptr += b1_src_bytes;
    const uint8_t* w2_ptr = ptr; ptr += w2_src_bytes;
    const uint8_t* b2_ptr = ptr;

    const size_t w2_pad_src_bytes = static_cast<size_t>(out_pad) * W * 2u;
    const size_t b2_pad_src_bytes = static_cast<size_t>(out_pad) * 2u;

    // Pack source staging buffer (64B aligned sections) with SHADER_DEVICE_ADDRESS_BIT
    const size_t src_w0_off = 0;
    const size_t src_b0_off = align64(src_w0_off + w0_src_bytes);
    const size_t src_w1_off = align64(src_b0_off + b0_src_bytes);
    const size_t src_b1_off = align64(src_w1_off + w1_src_bytes);
    const size_t src_w2_off = align64(src_b1_off + b1_src_bytes);
    const size_t src_b2_off = align64(src_w2_off + w2_pad_src_bytes);
    const size_t src_total  = align64(src_b2_off + b2_pad_src_bytes);

    std::vector<uint8_t> src_host(src_total, 0);
    std::memcpy(src_host.data() + src_w0_off, w0_ptr, w0_src_bytes);
    std::memcpy(src_host.data() + src_b0_off, b0_ptr, b0_src_bytes);
    std::memcpy(src_host.data() + src_w1_off, w1_ptr, w1_src_bytes);
    std::memcpy(src_host.data() + src_b1_off, b1_ptr, b1_src_bytes);
    std::memcpy(src_host.data() + src_w2_off, w2_ptr, w2_src_bytes); // rows 7..out_pad-1 remain 0.0h
    std::memcpy(src_host.data() + src_b2_off, b2_ptr, b2_src_bytes); // bias 7..out_pad-1 remain 0.0h

    AllocatedBuffer src_dev = upload_device_buffer(
        ctx, src_host.data(), src_total,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT
    );

    // Destination layout inside single Device-Local SSBO (64B aligned)
    ConvertedTinyMLP res{};
    res.mlp_hidden_dim = W;
    res.out_pad = out_pad;
    res.w0_off = 0u;
    res.b0_off = static_cast<uint32_t>(align64(res.w0_off + w0_dst_sz));
    res.w1_off = static_cast<uint32_t>(align64(res.b0_off + b0_src_bytes));
    res.b1_off = static_cast<uint32_t>(align64(res.w1_off + w1_dst_sz));
    res.w2_off = static_cast<uint32_t>(align64(res.b1_off + b1_src_bytes));
    res.b2_off = static_cast<uint32_t>(align64(res.w2_off + w2_dst_sz));
    res.converted_total_bytes = align64(res.b2_off + b2_pad_src_bytes);
    res.raw_decoder_bytes = expected_raw;
    res.coopvec_extra_bytes =
        static_cast<int64_t>(res.converted_total_bytes) - static_cast<int64_t>(expected_raw);

    res.device_buffer = create_buffer(
        ctx, res.converted_total_bytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE
    );

    // Record device-side matrix conversions via vkCmdConvertCooperativeVectorMatrixNV + bias copies
    size_t dst_sz_0 = w0_dst_sz;
    size_t dst_sz_1 = w1_dst_sz;
    size_t dst_sz_2 = w2_dst_sz;

    VkConvertCooperativeVectorMatrixInfoNV infos[3]{};
    auto fill_info = [&](VkConvertCooperativeVectorMatrixInfoNV& info, uint32_t rows, uint32_t cols,
                         size_t src_off, size_t src_sz, size_t dst_off, size_t* p_dst_sz) {
        info.sType = VK_STRUCTURE_TYPE_CONVERT_COOPERATIVE_VECTOR_MATRIX_INFO_NV;
        info.srcSize = src_sz;
        info.srcData.deviceAddress = src_dev.device_address + src_off;
        info.pDstSize = p_dst_sz;
        info.dstData.deviceAddress = res.device_buffer.device_address + dst_off;
        info.srcComponentType = VK_COMPONENT_TYPE_FLOAT16_KHR;
        info.dstComponentType = VK_COMPONENT_TYPE_FLOAT16_KHR;
        info.numRows = rows;
        info.numColumns = cols;
        info.srcLayout = VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_ROW_MAJOR_NV;
        info.srcStride = static_cast<size_t>(cols) * sizeof(uint16_t);
        info.dstLayout = VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_INFERENCING_OPTIMAL_NV;
        info.dstStride = 0;
    };

    fill_info(infos[0], W,       16u, src_w0_off, w0_src_bytes,     res.w0_off, &dst_sz_0);
    fill_info(infos[1], W,       W,   src_w1_off, w1_src_bytes,     res.w1_off, &dst_sz_1);
    fill_info(infos[2], out_pad, W,   src_w2_off, w2_pad_src_bytes, res.w2_off, &dst_sz_2);

    VkCommandBuffer cmd = ctx.begin_single_time_commands();
    ctx.pfnCmdConvertCooperativeVectorMatrixNV(cmd, 3u, infos);

    VkBufferCopy bias_copies[3]{};
    bias_copies[0] = {src_b0_off, res.b0_off, b0_src_bytes};
    bias_copies[1] = {src_b1_off, res.b1_off, b1_src_bytes};
    bias_copies[2] = {src_b2_off, res.b2_off, b2_pad_src_bytes};
    vkCmdCopyBuffer(cmd, src_dev.buffer, res.device_buffer.buffer, 3u, bias_copies);

    VkMemoryBarrier2 bar{};
    bar.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    bar.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    bar.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
    bar.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
    bar.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
    VkDependencyInfo dep{};
    dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &bar;
    vkCmdPipelineBarrier2(cmd, &dep);

    ctx.end_single_time_commands(cmd);
    destroy_buffer(ctx, src_dev);
    return res;
}

}  // namespace facet
