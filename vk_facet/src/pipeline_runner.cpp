#include "pipeline_runner.hpp"

#include "coopvec_utils.hpp"
#include "dds_loader.hpp"
#include "facet_loader.hpp"
#include "npy_writer.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>

namespace fs = std::filesystem;

namespace facet {

namespace {

constexpr double kPi = 3.14159265358979323846;

struct alignas(16) PushConstantsCPU {
    uint32_t out_width;
    uint32_t out_height;
    uint32_t dump_raw;
    uint32_t reserved0;
    float view_dir[4];
    float light_dir[4];
    float irradiance[4];
};
static_assert(sizeof(PushConstantsCPU) == 64, "PushConstantsCPU must be 64 bytes");

struct alignas(16) RBFMetaUBO {
    uint32_t grid_res;
    uint32_t pad[3];
};

struct alignas(16) GlobalMLPMetaUBO {
    uint32_t in_dim;
    uint32_t hidden_dim;
    uint32_t num_hidden;
    uint32_t out_dim;
    uint32_t extra0;
    uint32_t pad[3];
};

struct alignas(16) GridKANMetaUBO {
    uint32_t grid_res;
    uint32_t pad[3];
    float unorm_scale[12];
    float unorm_bias[12];
};

struct alignas(16) MultiScaleMetaUBO {
    uint32_t mlp_hidden_dim;
    uint32_t pad[3];
    float unorm_scale[16];
    float unorm_bias[16];
};

struct alignas(16) MultiScaleCoopVecMetaUBO {
    uint32_t mlp_hidden_dim;
    uint32_t out_pad;
    uint32_t w0_off;
    uint32_t b0_off;
    uint32_t w1_off;
    uint32_t b1_off;
    uint32_t w2_off;
    uint32_t b2_off;
    float unorm_scale[16];
    float unorm_bias[16];
};

struct alignas(16) HashGridMetaUBO {
    uint32_t max_table_size;
    uint32_t hash_prime;
    uint32_t mlp_hidden_dim;
    uint32_t pad0;
    uint32_t level_res[8];
    uint32_t level_byte_off[8];
    float unorm_scale[16];
    float unorm_bias[16];
};

struct alignas(16) HashGridCoopVecMetaUBO {
    uint32_t max_table_size;
    uint32_t hash_prime;
    uint32_t mlp_hidden_dim;
    uint32_t out_pad;
    uint32_t w0_off;
    uint32_t b0_off;
    uint32_t w1_off;
    uint32_t b1_off;
    uint32_t w2_off;
    uint32_t b2_off;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t level_res[8];
    uint32_t level_byte_off[8];
    float unorm_scale[16];
    float unorm_bias[16];
};

VkShaderModule load_shader_module(VkDevice device, const std::string& spv_name) {
    fs::path p = fs::path(FACET_SHADER_DIR) / (spv_name + ".spv");
    std::ifstream ifs(p, std::ios::binary | std::ios::ate);
    if (!ifs) {
        throw std::runtime_error("[SHADER_ERROR] Missing compiled SPIR-V file: " + p.string());
    }
    const std::streamsize sz = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    std::vector<uint32_t> code(static_cast<size_t>(sz) / sizeof(uint32_t));
    if (!ifs.read(reinterpret_cast<char*>(code.data()), sz)) {
        throw std::runtime_error("[SHADER_ERROR] Failed reading SPIR-V file: " + p.string());
    }

    VkShaderModuleCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    ci.codeSize = code.size() * sizeof(uint32_t);
    ci.pCode = code.data();
    VkShaderModule mod = VK_NULL_HANDLE;
    vk_check(vkCreateShaderModule(device, &ci, nullptr, &mod), "vkCreateShaderModule");
    return mod;
}

VkPipeline build_fullscreen_pipeline(
    VkDevice device,
    VkPipelineLayout layout,
    VkShaderModule vs,
    VkShaderModule fs,
    uint32_t num_color_attachments
) {
    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vs;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fs;
    stages[1].pName = "main";

    VkPipelineVertexInputStateCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;

    VkPipelineInputAssemblyStateCreateInfo ia{};
    ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkPipelineViewportStateCreateInfo vp{};
    vp.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vp.viewportCount = 1;
    vp.scissorCount = 1;

    VkPipelineRasterizationStateCreateInfo rs{};
    rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo ms{};
    ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineColorBlendAttachmentState blend_atts[2]{};
    for (uint32_t i = 0; i < num_color_attachments; ++i) {
        blend_atts[i].colorWriteMask =
            VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
            VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        blend_atts[i].blendEnable = VK_FALSE;
    }

    VkPipelineColorBlendStateCreateInfo cb{};
    cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cb.attachmentCount = num_color_attachments;
    cb.pAttachments = blend_atts;

    VkDynamicState dyn_states[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dyn{};
    dyn.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dyn.dynamicStateCount = 2;
    dyn.pDynamicStates = dyn_states;

    VkFormat color_fmts[2] = {VK_FORMAT_R32G32B32A32_SFLOAT, VK_FORMAT_R32G32B32A32_SFLOAT};
    VkPipelineRenderingCreateInfo rend_ci{};
    rend_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    rend_ci.colorAttachmentCount = num_color_attachments;
    rend_ci.pColorAttachmentFormats = color_fmts;

    VkGraphicsPipelineCreateInfo pci{};
    pci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    pci.pNext = &rend_ci;
    pci.stageCount = 2;
    pci.pStages = stages;
    pci.pVertexInputState = &vi;
    pci.pInputAssemblyState = &ia;
    pci.pViewportState = &vp;
    pci.pRasterizationState = &rs;
    pci.pMultisampleState = &ms;
    pci.pColorBlendState = &cb;
    pci.pDynamicState = &dyn;
    pci.layout = layout;

    VkPipeline pipe = VK_NULL_HANDLE;
    vk_check(vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &pci, nullptr, &pipe), "vkCreateGraphicsPipelines");
    return pipe;
}

void record_fullscreen_pass(
    VkCommandBuffer cmd,
    VkPipeline pipe,
    VkPipelineLayout layout,
    VkDescriptorSet desc_set,
    const PushConstantsCPU& pc,
    const std::vector<AllocatedImage>& targets,
    bool initial_from_undefined,
    VkRect2D scissor_override = {{0, 0}, {0, 0}}
) {
    for (const auto& t : targets) {
        transition_image_layout(
            cmd, t.image,
            initial_from_undefined ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            initial_from_undefined ? VK_PIPELINE_STAGE_2_NONE : VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            initial_from_undefined ? 0 : VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT
        );
    }

    VkRect2D sc = (scissor_override.extent.width > 0 && scissor_override.extent.height > 0)
                      ? scissor_override
                      : VkRect2D{{0, 0}, {pc.out_width, pc.out_height}};

    VkRenderingAttachmentInfo atts[2]{};
    for (size_t i = 0; i < targets.size(); ++i) {
        atts[i].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        atts[i].imageView = targets[i].view;
        atts[i].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        atts[i].loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        atts[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    }

    VkRenderingInfo ri{};
    ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    ri.renderArea = sc;
    ri.layerCount = 1;
    ri.colorAttachmentCount = static_cast<uint32_t>(targets.size());
    ri.pColorAttachments = atts;

    vkCmdBeginRendering(cmd, &ri);

    VkViewport vp{};
    vp.width = static_cast<float>(pc.out_width);
    vp.height = static_cast<float>(pc.out_height);
    vp.minDepth = 0.0f;
    vp.maxDepth = 1.0f;
    vkCmdSetViewport(cmd, 0, 1, &vp);
    vkCmdSetScissor(cmd, 0, 1, &sc);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &desc_set, 0, nullptr);
    vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(PushConstantsCPU), &pc);
    vkCmdDraw(cmd, 3, 1, 0, 0);

    vkCmdEndRendering(cmd);
}

std::vector<float> readback_rgba32f(const VulkanContext& ctx, const AllocatedImage& img) {
    const size_t num_floats = static_cast<size_t>(img.width) * img.height * 4u;
    const VkDeviceSize byte_size = num_floats * sizeof(float);
    AllocatedBuffer staging = create_buffer(
        ctx, byte_size, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO, VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT
    );

    VkCommandBuffer cmd = ctx.begin_single_time_commands();
    transition_image_layout(
        cmd, img.image,
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT
    );

    VkBufferImageCopy region{};
    region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    region.imageSubresource.layerCount = 1;
    region.imageExtent = {img.width, img.height, 1};
    vkCmdCopyImageToBuffer(cmd, img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, staging.buffer, 1, &region);
    ctx.end_single_time_commands(cmd);

    std::vector<float> out(num_floats);
    void* mapped = nullptr;
    vk_check(vmaMapMemory(ctx.allocator, staging.allocation, &mapped), "vmaMapMemory");
    std::memcpy(out.data(), mapped, static_cast<size_t>(byte_size));
    vmaUnmapMemory(ctx.allocator, staging.allocation);
    destroy_buffer(ctx, staging);
    return out;
}

double percentile_sorted(const std::vector<double>& sorted, double p) {
    if (sorted.empty()) return 0.0;
    double idx = p * static_cast<double>(sorted.size() - 1);
    size_t lo = static_cast<size_t>(std::floor(idx));
    size_t hi = std::min(lo + 1, sorted.size() - 1);
    double frac = idx - static_cast<double>(lo);
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

BenchSummary run_timestamp2_benchmark(
    const VulkanContext& ctx,
    VkPipeline pipe,
    VkPipelineLayout layout,
    VkDescriptorSet desc_set,
    const PushConstantsCPU& pc,
    const AllocatedImage& target,
    uint32_t warmup_frames,
    uint32_t bench_iters,
    uint32_t tiles
) {
    // Build horizontal scissor strips covering exact [0..out_width) x [0..out_height)
    std::vector<VkRect2D> tile_rects;
    for (uint32_t t = 0; t < tiles; ++t) {
        uint32_t y0 = (t * pc.out_height) / tiles;
        uint32_t y1 = ((t + 1u) * pc.out_height) / tiles;
        tile_rects.push_back({{0, static_cast<int32_t>(y0)}, {pc.out_width, y1 - y0}});
    }

    // 1. Warmup pass (submit per-tile when tiles > 1 or warmup <= 20 to stay strictly below WDDM TDR)
    bool first_touch = true;
    if (tiles > 1u || warmup_frames <= 20u) {
        for (uint32_t f = 0; f < warmup_frames; ++f) {
            for (uint32_t t = 0; t < tiles; ++t) {
                VkCommandBuffer cmd = ctx.begin_single_time_commands();
                record_fullscreen_pass(cmd, pipe, layout, desc_set, pc, {target}, first_touch, tile_rects[t]);
                ctx.end_single_time_commands(cmd);
                first_touch = false;
            }
        }
    } else {
        const uint32_t w_chunk = 25u;
        for (uint32_t base = 0; base < warmup_frames; base += w_chunk) {
            const uint32_t cnt = std::min(w_chunk, warmup_frames - base);
            VkCommandBuffer cmd = ctx.begin_single_time_commands();
            for (uint32_t f = 0; f < cnt; ++f) {
                record_fullscreen_pass(cmd, pipe, layout, desc_set, pc, {target}, first_touch);
                first_touch = false;
            }
            ctx.end_single_time_commands(cmd);
        }
    }

    // 2. Timestamp2 measurement pass with per-frame barrier isolation & anti-TDR submission chunking (NFR-08)
    const uint32_t total_slots = bench_iters * tiles * 2u;
    VkQueryPoolCreateInfo qpci{};
    qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpci.queryCount = total_slots;
    VkQueryPool qpool = VK_NULL_HANDLE;
    vk_check(vkCreateQueryPool(ctx.device, &qpci, nullptr, &qpool), "vkCreateQueryPool");

    if (tiles > 1u || bench_iters <= 50u) {
        for (uint32_t f = 0; f < bench_iters; ++f) {
            for (uint32_t t = 0; t < tiles; ++t) {
                const uint32_t q0 = (f * tiles + t) * 2u;
                const uint32_t q1 = q0 + 1u;
                VkCommandBuffer cmd = ctx.begin_single_time_commands();
                vkCmdResetQueryPool(cmd, qpool, q0, 2u);
                vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, qpool, q0);
                record_fullscreen_pass(cmd, pipe, layout, desc_set, pc, {target}, false, tile_rects[t]);
                vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, qpool, q1);
                ctx.end_single_time_commands(cmd);
            }
        }
    } else {
        const uint32_t chunk_size = 25u;
        for (uint32_t base = 0; base < bench_iters; base += chunk_size) {
            const uint32_t count = std::min(chunk_size, bench_iters - base);
            VkCommandBuffer cmd = ctx.begin_single_time_commands();
            vkCmdResetQueryPool(cmd, qpool, base * 2u, count * 2u);

            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t q0 = (base + i) * 2u;
                const uint32_t q1 = q0 + 1u;

                VkMemoryBarrier2 iso{};
                iso.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
                iso.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                iso.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
                iso.dstStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
                iso.dstAccessMask = 0;
                VkDependencyInfo dep{};
                dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
                dep.memoryBarrierCount = 1;
                dep.pMemoryBarriers = &iso;
                vkCmdPipelineBarrier2(cmd, &dep);

                vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, qpool, q0);
                record_fullscreen_pass(cmd, pipe, layout, desc_set, pc, {target}, false);
                vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, qpool, q1);
            }
            ctx.end_single_time_commands(cmd);
        }
    }

    std::vector<uint64_t> raw_ts(total_slots, 0);
    vk_check(
        vkGetQueryPoolResults(
            ctx.device, qpool, 0, total_slots,
            raw_ts.size() * sizeof(uint64_t), raw_ts.data(), sizeof(uint64_t),
            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT
        ),
        "vkGetQueryPoolResults"
    );
    vkDestroyQueryPool(ctx.device, qpool, nullptr);

    std::vector<double> ms_samples;
    ms_samples.reserve(bench_iters);
    const double tick_to_ms = static_cast<double>(ctx.timestamp_period_ns) * 1e-6;
    for (uint32_t f = 0; f < bench_iters; ++f) {
        double frame_ms = 0.0;
        for (uint32_t t = 0; t < tiles; ++t) {
            const uint32_t q0 = (f * tiles + t) * 2u;
            const uint64_t dt = raw_ts[q0 + 1u] - raw_ts[q0];
            frame_ms += static_cast<double>(dt) * tick_to_ms;
        }
        ms_samples.push_back(frame_ms);
    }
    std::sort(ms_samples.begin(), ms_samples.end());

    // Trim top 5% and bottom 5% outliers per FR-15
    const size_t trim = static_cast<size_t>(std::floor(ms_samples.size() * 0.05));
    std::vector<double> trimmed(ms_samples.begin() + trim, ms_samples.end() - trim);

    BenchSummary s{};
    s.trimmed_samples = static_cast<uint32_t>(trimmed.size());
    s.min_ms = trimmed.front();
    s.max_ms = trimmed.back();
    s.p50_ms = percentile_sorted(trimmed, 0.50);
    s.p95_ms = percentile_sorted(trimmed, 0.95);
    s.iqr_ms = percentile_sorted(trimmed, 0.75) - percentile_sorted(trimmed, 0.25);
    s.mean_ms = std::accumulate(trimmed.begin(), trimmed.end(), 0.0) / static_cast<double>(trimmed.size());
    return s;
}

}  // namespace

std::vector<AnalyticLightView> load_lights_json(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) {
        throw std::runtime_error("[LIGHTS_ERROR] Cannot open lights json: " + path);
    }
    nlohmann::json j = nlohmann::json::parse(ifs);
    std::vector<AnalyticLightView> views;
    for (const auto& item : j.at("views")) {
        auto sph_to_cart = [](double theta_deg, double phi_deg, float out[3]) {
            double th = theta_deg * kPi / 180.0;
            double ph = phi_deg * kPi / 180.0;
            double st = std::sin(th);
            double x = st * std::cos(ph);
            double y = st * std::sin(ph);
            double z = std::cos(th);
            double n = std::sqrt(x * x + y * y + z * z);
            out[0] = static_cast<float>(x / n);
            out[1] = static_cast<float>(y / n);
            out[2] = static_cast<float>(z / n);
        };
        AnalyticLightView v{};
        v.view_id = item.at("id").get<std::string>();
        v.group = item.at("group").get<std::string>();
        sph_to_cart(item.at("theta_v_deg").get<double>(), item.at("phi_v_deg").get<double>(), v.view_dir);
        sph_to_cart(item.at("theta_l_deg").get<double>(), item.at("phi_l_deg").get<double>(), v.light_dir);
        auto irr = item.at("irradiance");
        v.irradiance[0] = irr.at(0).get<float>();
        v.irradiance[1] = irr.at(1).get<float>();
        v.irradiance[2] = irr.at(2).get<float>();
        views.push_back(v);
    }
    if (views.empty()) {
        throw std::runtime_error("[LIGHTS_ERROR] No views found in: " + path);
    }
    return views;
}

void execute_facet_run(VulkanContext& ctx, const RunConfig& cfg) {
    // Hard NFR-04 guard: reject ASTC on desktop
    if (cfg.input_path.size() >= 5 &&
        cfg.input_path.substr(cfg.input_path.size() - 5) == ".astc") {
        throw std::runtime_error("[NFR-04] ASTC hardware decoding is forbidden on desktop GPUs (supports_astc=false).");
    }

    fs::create_directories(cfg.out_dir);
    const auto views = load_lights_json(cfg.lights_path);

    // Create linear CLAMP_TO_EDGE sampler (ADR-002 / LLD v1.0)
    VkSamplerCreateInfo sci{};
    sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sci.magFilter = VK_FILTER_LINEAR;
    sci.minFilter = VK_FILTER_LINEAR;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.maxAnisotropy = 1.0f;
    sci.anisotropyEnable = VK_FALSE;
    VkSampler lin_sampler = VK_NULL_HANDLE;
    vk_check(vkCreateSampler(ctx.device, &sci, nullptr, &lin_sampler), "vkCreateSampler");

    // Owned GPU resources cleaned up on exit
    std::vector<AllocatedBuffer> owned_buffers;
    std::vector<AllocatedImage> owned_images;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    VkDescriptorSet dset = VK_NULL_HANDLE;
    VkPipelineLayout pipe_layout = VK_NULL_HANDLE;
    VkPipeline pipe_relit = VK_NULL_HANDLE;
    VkPipeline pipe_raw = VK_NULL_HANDLE;
    VkShaderModule vs_mod = VK_NULL_HANDLE;
    VkShaderModule fs_relit_mod = VK_NULL_HANDLE;
    VkShaderModule fs_raw_mod = VK_NULL_HANDLE;

    auto cleanup = [&]() {
        vkDeviceWaitIdle(ctx.device);
        if (pipe_relit) vkDestroyPipeline(ctx.device, pipe_relit, nullptr);
        if (pipe_raw) vkDestroyPipeline(ctx.device, pipe_raw, nullptr);
        if (pipe_layout) vkDestroyPipelineLayout(ctx.device, pipe_layout, nullptr);
        if (vs_mod) vkDestroyShaderModule(ctx.device, vs_mod, nullptr);
        if (fs_relit_mod) vkDestroyShaderModule(ctx.device, fs_relit_mod, nullptr);
        if (fs_raw_mod) vkDestroyShaderModule(ctx.device, fs_raw_mod, nullptr);
        if (dpool) vkDestroyDescriptorPool(ctx.device, dpool, nullptr);
        if (dsl) vkDestroyDescriptorSetLayout(ctx.device, dsl, nullptr);
        for (auto& img : owned_images) destroy_image(ctx, img);
        for (auto& buf : owned_buffers) destroy_buffer(ctx, buf);
        if (lin_sampler) vkDestroySampler(ctx.device, lin_sampler, nullptr);
    };

    try {
        std::string shader_base;
        std::string model_label;
        uint32_t coop_out_pad = 0;
        int64_t coop_extra_bytes = 0;

        std::vector<VkDescriptorSetLayoutBinding> bindings;
        auto add_binding = [&](uint32_t b, VkDescriptorType t) {
            VkDescriptorSetLayoutBinding lb{};
            lb.binding = b;
            lb.descriptorType = t;
            lb.descriptorCount = 1;
            lb.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
            bindings.push_back(lb);
        };

        std::vector<VkDescriptorBufferInfo> buf_infos;
        std::vector<VkDescriptorImageInfo> img_infos;
        std::vector<std::pair<uint32_t, size_t>> buf_writes; // (binding, idx in buf_infos)
        std::vector<std::tuple<uint32_t, VkDescriptorType, size_t>> img_writes;

        if (cfg.mode == "bcn" || cfg.exec_path == "tmu") {
            if (!ctx.supports_bc) {
                throw std::runtime_error("[NFR-04] Device does not support textureCompressionBC.");
            }
            fs::path dds_dir(cfg.input_path);
            DdsImage d_alb = load_dds_file((dds_dir / "albedo_bc7.dds").string(), DdsFormatKind::BC7_SRGB);
            DdsImage d_nrm = load_dds_file((dds_dir / "normal_bc5.dds").string(), DdsFormatKind::BC5_UNORM);
            DdsImage d_rgh = load_dds_file((dds_dir / "rough_bc4.dds").string(), DdsFormatKind::BC4_UNORM);
            DdsImage d_met = load_dds_file((dds_dir / "metal_bc4.dds").string(), DdsFormatKind::BC4_UNORM);

            owned_images.push_back(upload_texture_2d(ctx, d_alb.width, d_alb.height, VK_FORMAT_BC7_SRGB_BLOCK, d_alb.data.data(), d_alb.data.size()));
            owned_images.push_back(upload_texture_2d(ctx, d_nrm.width, d_nrm.height, VK_FORMAT_BC5_UNORM_BLOCK, d_nrm.data.data(), d_nrm.data.size()));
            owned_images.push_back(upload_texture_2d(ctx, d_rgh.width, d_rgh.height, VK_FORMAT_BC4_UNORM_BLOCK, d_rgh.data.data(), d_rgh.data.size()));
            owned_images.push_back(upload_texture_2d(ctx, d_met.width, d_met.height, VK_FORMAT_BC4_UNORM_BLOCK, d_met.data.data(), d_met.data.size()));

            add_binding(0, VK_DESCRIPTOR_TYPE_SAMPLER);
            add_binding(1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE);
            add_binding(2, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE);
            add_binding(3, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE);
            add_binding(4, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE);

            img_infos.push_back({lin_sampler, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED});
            img_writes.push_back({0, VK_DESCRIPTOR_TYPE_SAMPLER, 0});
            for (uint32_t i = 0; i < 4; ++i) {
                img_infos.push_back({VK_NULL_HANDLE, owned_images[i].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL});
                img_writes.push_back({1u + i, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, img_infos.size() - 1});
            }

            shader_base = "bcn_tmu";
            model_label = "BCn-Mip";
        } else {
            FacetAsset asset = load_facet_file(cfg.input_path);
            model_label = model_type_name(asset.header.model_type);
            const bool use_coopvec = (cfg.exec_path == "coopvec");

            if (use_coopvec &&
                asset.header.model_type != MODEL_TYPE_MULTISCALE_GRID &&
                asset.header.model_type != MODEL_TYPE_HASH_GRID) {
                throw std::runtime_error(
                    "[NFR-04] --exec coopvec is only defined for TinyMLP architectures (Multi-Scale Grid / HashGrid)."
                );
            }

            if (asset.header.model_type == MODEL_TYPE_FOURIER_MLP ||
                asset.header.model_type == MODEL_TYPE_SIREN) {
                GlobalMLPMetaUBO ubo{};
                ubo.in_dim = asset.meta.mlp_in_dim;
                ubo.hidden_dim = asset.meta.mlp_hidden_dim;
                ubo.num_hidden = asset.meta.mlp_num_hidden;
                ubo.out_dim = asset.meta.mlp_out_dim;
                ubo.extra0 = asset.meta.extra_u32_0;

                owned_buffers.push_back(upload_device_buffer(ctx, &ubo, sizeof(ubo), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT));
                owned_buffers.push_back(upload_device_buffer(ctx, asset.decoder_bytes.data(), asset.decoder_bytes.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT));

                add_binding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
                add_binding(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
                buf_infos.push_back({owned_buffers[0].buffer, 0, sizeof(ubo)});
                buf_infos.push_back({owned_buffers[1].buffer, 0, owned_buffers[1].size});
                buf_writes.push_back({0, 0});
                buf_writes.push_back({1, 1});

                shader_base = (asset.header.model_type == MODEL_TYPE_FOURIER_MLP) ? "fourier_mlp" : "siren";
            } else if (asset.header.model_type == MODEL_TYPE_LOCAL_RBF) {
                RBFMetaUBO ubo{};
                ubo.grid_res = asset.level_res.at(0);

                owned_buffers.push_back(upload_device_buffer(ctx, &ubo, sizeof(ubo), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT));
                owned_buffers.push_back(upload_device_buffer(ctx, asset.grid_bytes.data(), asset.grid_bytes.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT));

                add_binding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
                add_binding(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
                buf_infos.push_back({owned_buffers[0].buffer, 0, sizeof(ubo)});
                buf_infos.push_back({owned_buffers[1].buffer, 0, owned_buffers[1].size});
                buf_writes.push_back({0, 0});
                buf_writes.push_back({1, 1});

                shader_base = "local_rbf";
            } else if (asset.header.model_type == MODEL_TYPE_GRID_KAN) {
                GridKANMetaUBO ubo{};
                ubo.grid_res = asset.level_res.at(0);
                std::memcpy(ubo.unorm_scale, asset.unorm_scale.data(), 12 * sizeof(float));
                std::memcpy(ubo.unorm_bias, asset.unorm_bias.data(), 12 * sizeof(float));

                owned_buffers.push_back(upload_device_buffer(ctx, &ubo, sizeof(ubo), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT));
                owned_buffers.push_back(upload_device_buffer(ctx, asset.grid_bytes.data(), asset.grid_bytes.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT));
                owned_buffers.push_back(upload_device_buffer(ctx, asset.decoder_bytes.data(), asset.decoder_bytes.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT));

                add_binding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
                add_binding(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
                add_binding(2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
                buf_infos.push_back({owned_buffers[0].buffer, 0, sizeof(ubo)});
                buf_infos.push_back({owned_buffers[1].buffer, 0, owned_buffers[1].size});
                buf_infos.push_back({owned_buffers[2].buffer, 0, owned_buffers[2].size});
                buf_writes.push_back({0, 0});
                buf_writes.push_back({1, 1});
                buf_writes.push_back({2, 2});

                shader_base = "grid_kan";
            } else if (asset.header.model_type == MODEL_TYPE_MULTISCALE_GRID) {
                const uint32_t W = asset.meta.mlp_hidden_dim;
                // Upload 4x VkImage (R8G8B8A8_UNORM) hardware TMU textures
                size_t g_off = 0;
                for (uint32_t lv = 0; lv < 4; ++lv) {
                    const uint32_t r = asset.level_res.at(lv);
                    const size_t lv_bytes = static_cast<size_t>(r) * r * 4u;
                    owned_images.push_back(upload_texture_2d(
                        ctx, r, r, VK_FORMAT_R8G8B8A8_UNORM, asset.grid_bytes.data() + g_off, lv_bytes
                    ));
                    g_off += lv_bytes;
                }

                if (use_coopvec) {
                    ConvertedTinyMLP cv = convert_tinymlp_for_coopvec(ctx, asset);
                    coop_out_pad = cv.out_pad;
                    coop_extra_bytes = cv.coopvec_extra_bytes;

                    MultiScaleCoopVecMetaUBO ubo{};
                    ubo.mlp_hidden_dim = W;
                    ubo.out_pad = cv.out_pad;
                    ubo.w0_off = cv.w0_off; ubo.b0_off = cv.b0_off;
                    ubo.w1_off = cv.w1_off; ubo.b1_off = cv.b1_off;
                    ubo.w2_off = cv.w2_off; ubo.b2_off = cv.b2_off;
                    std::memcpy(ubo.unorm_scale, asset.unorm_scale.data(), 16 * sizeof(float));
                    std::memcpy(ubo.unorm_bias, asset.unorm_bias.data(), 16 * sizeof(float));

                    owned_buffers.push_back(upload_device_buffer(ctx, &ubo, sizeof(ubo), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT));
                    owned_buffers.push_back(cv.device_buffer);
                    shader_base = "multiscale_coopvec_w" + std::to_string(W) + "_p" + std::to_string(cv.out_pad);
                } else {
                    MultiScaleMetaUBO ubo{};
                    ubo.mlp_hidden_dim = W;
                    std::memcpy(ubo.unorm_scale, asset.unorm_scale.data(), 16 * sizeof(float));
                    std::memcpy(ubo.unorm_bias, asset.unorm_bias.data(), 16 * sizeof(float));

                    owned_buffers.push_back(upload_device_buffer(ctx, &ubo, sizeof(ubo), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT));
                    owned_buffers.push_back(upload_device_buffer(ctx, asset.decoder_bytes.data(), asset.decoder_bytes.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT));
                    shader_base = "multiscale_scalar_w" + std::to_string(W);
                }

                add_binding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
                add_binding(1, VK_DESCRIPTOR_TYPE_SAMPLER);
                add_binding(2, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE);
                add_binding(3, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE);
                add_binding(4, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE);
                add_binding(5, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE);
                add_binding(6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);

                buf_infos.push_back({owned_buffers[0].buffer, 0, owned_buffers[0].size});
                buf_infos.push_back({owned_buffers[1].buffer, 0, owned_buffers[1].size});
                buf_writes.push_back({0, 0});
                buf_writes.push_back({6, 1});

                img_infos.push_back({lin_sampler, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED});
                img_writes.push_back({1, VK_DESCRIPTOR_TYPE_SAMPLER, 0});
                for (uint32_t lv = 0; lv < 4; ++lv) {
                    img_infos.push_back({VK_NULL_HANDLE, owned_images[lv].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL});
                    img_writes.push_back({2u + lv, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, img_infos.size() - 1});
                }
            } else if (asset.header.model_type == MODEL_TYPE_HASH_GRID) {
                const uint32_t W = asset.meta.mlp_hidden_dim;
                const uint32_t T = asset.meta.extra_u32_0;
                const uint32_t prime = asset.meta.extra_u32_1 ? asset.meta.extra_u32_1 : 2654435761u;

                uint32_t lv_res[8]{};
                uint32_t lv_off[8]{};
                uint32_t cur_off = 0;
                for (uint32_t lv = 0; lv < 8; ++lv) {
                    lv_res[lv] = asset.level_res.at(lv);
                    lv_off[lv] = cur_off;
                    uint32_t ent = std::min<uint32_t>(lv_res[lv] * lv_res[lv], T);
                    cur_off += ent * 2u;
                }

                if (use_coopvec) {
                    ConvertedTinyMLP cv = convert_tinymlp_for_coopvec(ctx, asset);
                    coop_out_pad = cv.out_pad;
                    coop_extra_bytes = cv.coopvec_extra_bytes;

                    HashGridCoopVecMetaUBO ubo{};
                    ubo.max_table_size = T;
                    ubo.hash_prime = prime;
                    ubo.mlp_hidden_dim = W;
                    ubo.out_pad = cv.out_pad;
                    ubo.w0_off = cv.w0_off; ubo.b0_off = cv.b0_off;
                    ubo.w1_off = cv.w1_off; ubo.b1_off = cv.b1_off;
                    ubo.w2_off = cv.w2_off; ubo.b2_off = cv.b2_off;
                    std::memcpy(ubo.level_res, lv_res, sizeof(lv_res));
                    std::memcpy(ubo.level_byte_off, lv_off, sizeof(lv_off));
                    std::memcpy(ubo.unorm_scale, asset.unorm_scale.data(), 16 * sizeof(float));
                    std::memcpy(ubo.unorm_bias, asset.unorm_bias.data(), 16 * sizeof(float));

                    owned_buffers.push_back(upload_device_buffer(ctx, &ubo, sizeof(ubo), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT));
                    owned_buffers.push_back(upload_device_buffer(ctx, asset.grid_bytes.data(), asset.grid_bytes.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT));
                    owned_buffers.push_back(cv.device_buffer);
                    shader_base = "hashgrid_coopvec_w" + std::to_string(W) + "_p" + std::to_string(cv.out_pad);
                } else {
                    HashGridMetaUBO ubo{};
                    ubo.max_table_size = T;
                    ubo.hash_prime = prime;
                    ubo.mlp_hidden_dim = W;
                    std::memcpy(ubo.level_res, lv_res, sizeof(lv_res));
                    std::memcpy(ubo.level_byte_off, lv_off, sizeof(lv_off));
                    std::memcpy(ubo.unorm_scale, asset.unorm_scale.data(), 16 * sizeof(float));
                    std::memcpy(ubo.unorm_bias, asset.unorm_bias.data(), 16 * sizeof(float));

                    owned_buffers.push_back(upload_device_buffer(ctx, &ubo, sizeof(ubo), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT));
                    owned_buffers.push_back(upload_device_buffer(ctx, asset.grid_bytes.data(), asset.grid_bytes.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT));
                    owned_buffers.push_back(upload_device_buffer(ctx, asset.decoder_bytes.data(), asset.decoder_bytes.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT));
                    shader_base = "hashgrid_scalar_w" + std::to_string(W);
                }

                add_binding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
                add_binding(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
                add_binding(2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
                buf_infos.push_back({owned_buffers[0].buffer, 0, owned_buffers[0].size});
                buf_infos.push_back({owned_buffers[1].buffer, 0, owned_buffers[1].size});
                buf_infos.push_back({owned_buffers[2].buffer, 0, owned_buffers[2].size});
                buf_writes.push_back({0, 0});
                buf_writes.push_back({1, 1});
                buf_writes.push_back({2, 2});
            }
        }

        // Build DescriptorSetLayout, DescriptorPool, DescriptorSet
        VkDescriptorSetLayoutCreateInfo dsl_ci{};
        dsl_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dsl_ci.bindingCount = static_cast<uint32_t>(bindings.size());
        dsl_ci.pBindings = bindings.data();
        vk_check(vkCreateDescriptorSetLayout(ctx.device, &dsl_ci, nullptr, &dsl), "vkCreateDescriptorSetLayout");

        VkDescriptorPoolSize pool_sizes[4] = {
            {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 4},
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 8},
            {VK_DESCRIPTOR_TYPE_SAMPLER, 4},
            {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 16},
        };
        VkDescriptorPoolCreateInfo dp_ci{};
        dp_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dp_ci.maxSets = 1;
        dp_ci.poolSizeCount = 4;
        dp_ci.pPoolSizes = pool_sizes;
        vk_check(vkCreateDescriptorPool(ctx.device, &dp_ci, nullptr, &dpool), "vkCreateDescriptorPool");

        VkDescriptorSetAllocateInfo ds_ai{};
        ds_ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ds_ai.descriptorPool = dpool;
        ds_ai.descriptorSetCount = 1;
        ds_ai.pSetLayouts = &dsl;
        vk_check(vkAllocateDescriptorSets(ctx.device, &ds_ai, &dset), "vkAllocateDescriptorSets");

        std::vector<VkWriteDescriptorSet> writes;
        for (const auto& [b, idx] : buf_writes) {
            VkWriteDescriptorSet w{};
            w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w.dstSet = dset;
            w.dstBinding = b;
            w.descriptorCount = 1;
            w.descriptorType = (b == 0) ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            w.pBufferInfo = &buf_infos[idx];
            writes.push_back(w);
        }
        for (const auto& [b, dt, idx] : img_writes) {
            VkWriteDescriptorSet w{};
            w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w.dstSet = dset;
            w.dstBinding = b;
            w.descriptorCount = 1;
            w.descriptorType = dt;
            w.pImageInfo = &img_infos[idx];
            writes.push_back(w);
        }
        vkUpdateDescriptorSets(ctx.device, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);

        // PipelineLayout with 64B fragment PushConstants
        VkPushConstantRange pcr{};
        pcr.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
        pcr.offset = 0;
        pcr.size = sizeof(PushConstantsCPU);

        VkPipelineLayoutCreateInfo pl_ci{};
        pl_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pl_ci.setLayoutCount = 1;
        pl_ci.pSetLayouts = &dsl;
        pl_ci.pushConstantRangeCount = 1;
        pl_ci.pPushConstantRanges = &pcr;
        vk_check(vkCreatePipelineLayout(ctx.device, &pl_ci, nullptr, &pipe_layout), "vkCreatePipelineLayout");

        vs_mod = load_shader_module(ctx.device, "fullscreen_vs");
        if (cfg.dump_relit || cfg.mode == "bench") {
            fs_relit_mod = load_shader_module(ctx.device, shader_base + "_relit");
            pipe_relit = build_fullscreen_pipeline(ctx.device, pipe_layout, vs_mod, fs_relit_mod, 1u);
        }
        if (cfg.dump_raw) {
            fs_raw_mod = load_shader_module(ctx.device, shader_base + "_raw");
            pipe_raw = build_fullscreen_pipeline(ctx.device, pipe_layout, vs_mod, fs_raw_mod, 2u);
        }

        // Render targets
        const VkImageUsageFlags rt_usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        AllocatedImage rt0 = create_image_2d(ctx, cfg.width, cfg.height, VK_FORMAT_R32G32B32A32_SFLOAT, rt_usage);
        owned_images.push_back(rt0);
        AllocatedImage rt1{};
        if (cfg.dump_raw) {
            rt1 = create_image_2d(ctx, cfg.width, cfg.height, VK_FORMAT_R32G32B32A32_SFLOAT, rt_usage);
            owned_images.push_back(rt1);
        }

        auto make_pc = [&](const AnalyticLightView& v, uint32_t is_raw) {
            PushConstantsCPU pc{};
            pc.out_width = cfg.width;
            pc.out_height = cfg.height;
            pc.dump_raw = is_raw;
            pc.view_dir[0] = v.view_dir[0]; pc.view_dir[1] = v.view_dir[1]; pc.view_dir[2] = v.view_dir[2];
            pc.light_dir[0] = v.light_dir[0]; pc.light_dir[1] = v.light_dir[1]; pc.light_dir[2] = v.light_dir[2];
            pc.irradiance[0] = v.irradiance[0]; pc.irradiance[1] = v.irradiance[1]; pc.irradiance[2] = v.irradiance[2];
            return pc;
        };

        // 1. Dump raw 7-channel decoded buffer (Layer 1 parity)
        if (cfg.dump_raw) {
            PushConstantsCPU pc = make_pc(views[0], 1u);
            VkCommandBuffer cmd = ctx.begin_single_time_commands();
            record_fullscreen_pass(cmd, pipe_raw, pipe_layout, dset, pc, {rt0, rt1}, true);
            ctx.end_single_time_commands(cmd);

            auto raw0 = readback_rgba32f(ctx, rt0);
            auto raw1 = readback_rgba32f(ctx, rt1);
            const size_t npix = static_cast<size_t>(cfg.width) * cfg.height;
            std::vector<float> packed7(npix * 7u);
            for (size_t i = 0; i < npix; ++i) {
                packed7[i * 7u + 0] = raw0[i * 4u + 0];
                packed7[i * 7u + 1] = raw0[i * 4u + 1];
                packed7[i * 7u + 2] = raw0[i * 4u + 2];
                packed7[i * 7u + 3] = raw0[i * 4u + 3];
                packed7[i * 7u + 4] = raw1[i * 4u + 0];
                packed7[i * 7u + 5] = raw1[i * 4u + 1];
                packed7[i * 7u + 6] = raw1[i * 4u + 2];
            }
            write_npy_f32((fs::path(cfg.out_dir) / "raw_decoded.npy").string(), packed7.data(), {cfg.height, cfg.width, 7u});
        }

        // 2. Dump all 8 analytic relit sRGB views (Layer 2 parity)
        if (cfg.dump_relit) {
            const size_t npix = static_cast<size_t>(cfg.width) * cfg.height;
            std::vector<float> rgb3(npix * 3u);
            for (size_t vi = 0; vi < views.size(); ++vi) {
                PushConstantsCPU pc = make_pc(views[vi], 0u);
                VkCommandBuffer cmd = ctx.begin_single_time_commands();
                record_fullscreen_pass(cmd, pipe_relit, pipe_layout, dset, pc, {rt0}, true);
                ctx.end_single_time_commands(cmd);

                auto rgba = readback_rgba32f(ctx, rt0);
                for (size_t i = 0; i < npix; ++i) {
                    rgb3[i * 3u + 0] = rgba[i * 4u + 0];
                    rgb3[i * 3u + 1] = rgba[i * 4u + 1];
                    rgb3[i * 3u + 2] = rgba[i * 4u + 2];
                }
                std::string fname = "relit_" + views[vi].view_id + ".npy";
                write_npy_f32((fs::path(cfg.out_dir) / fname).string(), rgb3.data(), {cfg.height, cfg.width, 3u});
            }
        }

        // 3. Hardware timestamp2 benchmark (FR-15, NFR-03)
        if (cfg.mode == "bench") {
            // Use view 0 (representative analytical view; shading cost is identical across all views)
            PushConstantsCPU pc = make_pc(views[0], 0u);
            BenchSummary bs = run_timestamp2_benchmark(
                ctx, pipe_relit, pipe_layout, dset, pc, rt0, cfg.warmup_frames, cfg.bench_iters, cfg.tiles
            );
            bs.out_pad = coop_out_pad;
            bs.coopvec_extra_bytes = coop_extra_bytes;

            nlohmann::json out_j = {
                {"device_name", ctx.device_name},
                {"model", model_label},
                {"shader", shader_base},
                {"exec_path", cfg.exec_path},
                {"input_path", cfg.input_path},
                {"width", cfg.width},
                {"height", cfg.height},
                {"warmup_frames", cfg.warmup_frames},
                {"bench_iters", cfg.bench_iters},
                {"trimmed_samples", bs.trimmed_samples},
                {"p50_ms", bs.p50_ms},
                {"p95_ms", bs.p95_ms},
                {"iqr_ms", bs.iqr_ms},
                {"min_ms", bs.min_ms},
                {"max_ms", bs.max_ms},
                {"mean_ms", bs.mean_ms},
                {"out_pad", bs.out_pad},
                {"coopvec_extra_bytes", bs.coopvec_extra_bytes},
                {"validation_errors", ctx.validation_error_count.load()}
            };
            std::ofstream ofs(fs::path(cfg.out_dir) / "bench_result.json");
            ofs << out_j.dump(2) << std::endl;
            std::cout << "[BENCH] " << shader_base << " (" << cfg.width << "x" << cfg.height
                      << ") | P50=" << bs.p50_ms << " ms | P95=" << bs.p95_ms
                      << " ms | IQR=" << bs.iqr_ms << " ms" << std::endl;
        }

        cleanup();
    } catch (...) {
        cleanup();
        throw;
    }
}

}  // namespace facet
