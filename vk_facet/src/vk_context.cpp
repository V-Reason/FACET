#define VOLK_IMPLEMENTATION
#include <volk.h>

#define VMA_IMPLEMENTATION
#define VMA_STATIC_VULKAN_FUNCTIONS 0
#define VMA_DYNAMIC_VULKAN_FUNCTIONS 1
#include <vk_mem_alloc.h>

#include "vk_context.hpp"

#include <VkBootstrap.h>

#include <cstring>
#include <iostream>
#include <stdexcept>

namespace facet {

void vk_check(VkResult res, const char* expr) {
    if (res != VK_SUCCESS) {
        throw std::runtime_error(
            std::string("[VK_ERROR] ") + expr + " failed with VkResult=" + std::to_string(static_cast<int>(res))
        );
    }
}

namespace {

VKAPI_ATTR VkBool32 VKAPI_CALL debug_callback(
    VkDebugUtilsMessageSeverityFlagBitsEXT severity,
    VkDebugUtilsMessageTypeFlagsEXT type,
    const VkDebugUtilsMessengerCallbackDataEXT* cb_data,
    void* user_data
) {
    auto* ctx = reinterpret_cast<VulkanContext*>(user_data);
    if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) {
        if (ctx) {
            ctx->validation_error_count.fetch_add(1, std::memory_order_relaxed);
        }
        std::cerr << "[VK_VALIDATION_ERROR] " << (cb_data && cb_data->pMessage ? cb_data->pMessage : "(null)")
                  << std::endl;
    } else if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) {
        std::cerr << "[VK_VALIDATION_WARN] " << (cb_data && cb_data->pMessage ? cb_data->pMessage : "(null)")
                  << std::endl;
    }
    return VK_FALSE;
}

}  // namespace

void VulkanContext::init(bool enable_validation, bool force_disable_coopvec) {
    validation_enabled = enable_validation;
    vk_check(volkInitialize(), "volkInitialize()");

    vkb::InstanceBuilder inst_builder;
    inst_builder.set_app_name("vk_facet")
        .set_engine_name("FACET")
        .require_api_version(1, 4, 0)
        .set_headless(true);

    if (enable_validation) {
        inst_builder.request_validation_layers(true)
            .set_debug_callback(debug_callback)
            .set_debug_callback_user_data_pointer(this);
    }

    auto inst_ret = inst_builder.build();
    if (!inst_ret) {
        throw std::runtime_error("[VK_ERROR] Failed to create Vulkan 1.4 instance: " + inst_ret.error().message());
    }
    vkb::Instance vkb_inst = inst_ret.value();
    instance = vkb_inst.instance;
    debug_messenger = vkb_inst.debug_messenger;
    volkLoadInstance(instance);

    VkPhysicalDeviceFeatures req_features{};
    req_features.textureCompressionBC = VK_TRUE;
    req_features.shaderInt16 = VK_TRUE;

    VkPhysicalDeviceVulkan11Features req11{};
    req11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    req11.storageBuffer16BitAccess = VK_TRUE;
    req11.uniformAndStorageBuffer16BitAccess = VK_TRUE;
    req11.shaderDrawParameters = VK_TRUE;

    VkPhysicalDeviceVulkan12Features req12{};
    req12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    req12.storageBuffer8BitAccess = VK_TRUE;
    req12.uniformAndStorageBuffer8BitAccess = VK_TRUE;
    req12.shaderFloat16 = VK_TRUE;
    req12.shaderInt8 = VK_TRUE;
    req12.bufferDeviceAddress = VK_TRUE;
    req12.vulkanMemoryModel = VK_TRUE;
    req12.vulkanMemoryModelDeviceScope = VK_TRUE;

    VkPhysicalDeviceVulkan13Features req13{};
    req13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    req13.dynamicRendering = VK_TRUE;
    req13.synchronization2 = VK_TRUE;

    vkb::PhysicalDeviceSelector selector{vkb_inst};
    auto phys_ret = selector
                        .set_minimum_version(1, 4)
                        .prefer_gpu_device_type(vkb::PreferredDeviceType::discrete)
                        .require_present(false)
                        .set_required_features(req_features)
                        .set_required_features_11(req11)
                        .set_required_features_12(req12)
                        .set_required_features_13(req13)
                        .select();
    if (!phys_ret) {
        throw std::runtime_error("[VK_ERROR] Failed to select Vulkan 1.4 discrete GPU: " + phys_ret.error().message());
    }

    vkb::PhysicalDevice vkb_phys = phys_ret.value();
    physical_device = vkb_phys.physical_device;

    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(physical_device, &props);
    device_name = props.deviceName;
    api_version = props.apiVersion;
    timestamp_period_ns = props.limits.timestampPeriod;

    VkPhysicalDeviceFeatures supported_feats{};
    vkGetPhysicalDeviceFeatures(physical_device, &supported_feats);
    supports_bc = (supported_feats.textureCompressionBC == VK_TRUE);
    supports_astc = (supported_feats.textureCompressionASTC_LDR == VK_TRUE);

    // Probe VK_NV_cooperative_vector support without silently falling back (NFR-04)
    bool has_coopvec_ext = !force_disable_coopvec &&
                           vkb_phys.is_extension_present(VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME);
    coopvec.extension_present = has_coopvec_ext;

    VkPhysicalDeviceCooperativeVectorFeaturesNV coopvec_feats{};
    coopvec_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_VECTOR_FEATURES_NV;
    if (has_coopvec_ext) {
        VkPhysicalDeviceFeatures2 query_f2{};
        query_f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        query_f2.pNext = &coopvec_feats;
        vkGetPhysicalDeviceFeatures2(physical_device, &query_f2);

        if (coopvec_feats.cooperativeVector == VK_TRUE) {
            vkb_phys.enable_extension_if_present(VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME);
            coopvec.feature_enabled = true;
        }
    }

    // Enable VK_EXT_shader_replicated_composites if present (used by Slang CoopVec broadcast constructors)
    bool has_rep_comp = vkb_phys.is_extension_present(VK_EXT_SHADER_REPLICATED_COMPOSITES_EXTENSION_NAME);
    VkPhysicalDeviceShaderReplicatedCompositesFeaturesEXT enable_rep_comp{};
    enable_rep_comp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_REPLICATED_COMPOSITES_FEATURES_EXT;
    enable_rep_comp.shaderReplicatedComposites = VK_TRUE;
    if (has_rep_comp) {
        vkb_phys.enable_extension_if_present(VK_EXT_SHADER_REPLICATED_COMPOSITES_EXTENSION_NAME);
    }

    VkPhysicalDeviceCooperativeVectorFeaturesNV enable_cv{};
    enable_cv.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_VECTOR_FEATURES_NV;
    enable_cv.cooperativeVector = VK_TRUE;
    enable_cv.cooperativeVectorTraining = VK_FALSE;

    vkb::DeviceBuilder dev_builder{vkb_phys};
    if (coopvec.feature_enabled) {
        dev_builder.add_pNext(&enable_cv);
    }
    if (has_rep_comp) {
        dev_builder.add_pNext(&enable_rep_comp);
    }
    auto dev_ret = dev_builder.build();
    if (!dev_ret) {
        throw std::runtime_error("[VK_ERROR] Failed to create Vulkan device: " + dev_ret.error().message());
    }
    vkb::Device vkb_dev = dev_ret.value();
    device = vkb_dev.device;
    graphics_queue = vkb_dev.get_queue(vkb::QueueType::graphics).value();
    graphics_queue_family = vkb_dev.get_queue_index(vkb::QueueType::graphics).value();

    volkLoadDevice(device);

    // Explicitly resolve VK_NV_cooperative_vector entry points (independent of volk tag version)
    pfnGetPhysicalDeviceCooperativeVectorPropertiesNV =
        reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeVectorPropertiesNV>(
            vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceCooperativeVectorPropertiesNV")
        );
    pfnConvertCooperativeVectorMatrixNV =
        reinterpret_cast<PFN_vkConvertCooperativeVectorMatrixNV>(
            vkGetDeviceProcAddr(device, "vkConvertCooperativeVectorMatrixNV")
        );
    pfnCmdConvertCooperativeVectorMatrixNV =
        reinterpret_cast<PFN_vkCmdConvertCooperativeVectorMatrixNV>(
            vkGetDeviceProcAddr(device, "vkCmdConvertCooperativeVectorMatrixNV")
        );

    // Query CoopVec properties & stage capabilities via vkGetPhysicalDeviceCooperativeVectorPropertiesNV
    if (coopvec.feature_enabled) {
        VkPhysicalDeviceCooperativeVectorPropertiesNV cv_props{};
        cv_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_VECTOR_PROPERTIES_NV;
        VkPhysicalDeviceProperties2 p2{};
        p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        p2.pNext = &cv_props;
        vkGetPhysicalDeviceProperties2(physical_device, &p2);

        coopvec.fragment_stage_supported =
            (cv_props.cooperativeVectorSupportedStages & VK_SHADER_STAGE_FRAGMENT_BIT) != 0;
        coopvec.max_components = cv_props.maxCooperativeVectorComponents;

        if (pfnGetPhysicalDeviceCooperativeVectorPropertiesNV) {
            uint32_t count = 0;
            pfnGetPhysicalDeviceCooperativeVectorPropertiesNV(physical_device, &count, nullptr);
            if (count > 0) {
                coopvec.properties.resize(count);
                for (auto& p : coopvec.properties) {
                    p.sType = VK_STRUCTURE_TYPE_COOPERATIVE_VECTOR_PROPERTIES_NV;
                    p.pNext = nullptr;
                }
                pfnGetPhysicalDeviceCooperativeVectorPropertiesNV(physical_device, &count, coopvec.properties.data());
                for (const auto& p : coopvec.properties) {
                    if (p.inputType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                        p.inputInterpretation == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                        p.matrixInterpretation == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                        p.biasInterpretation == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                        p.resultType == VK_COMPONENT_TYPE_FLOAT16_KHR) {
                        coopvec.fp16_inference_supported = true;
                        break;
                    }
                }
            }
        }
    }

    VkCommandPoolCreateInfo pool_ci{};
    pool_ci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pool_ci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pool_ci.queueFamilyIndex = graphics_queue_family;
    vk_check(vkCreateCommandPool(device, &pool_ci, nullptr, &command_pool), "vkCreateCommandPool");

    VmaVulkanFunctions vma_funcs{};
    vma_funcs.vkGetInstanceProcAddr = vkGetInstanceProcAddr;
    vma_funcs.vkGetDeviceProcAddr = vkGetDeviceProcAddr;

    VmaAllocatorCreateInfo alloc_ci{};
    alloc_ci.flags = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
    alloc_ci.vulkanApiVersion = VK_API_VERSION_1_4;
    alloc_ci.physicalDevice = physical_device;
    alloc_ci.device = device;
    alloc_ci.instance = instance;
    alloc_ci.pVulkanFunctions = &vma_funcs;
    vk_check(vmaCreateAllocator(&alloc_ci, &allocator), "vmaCreateAllocator");
}

void VulkanContext::destroy() {
    if (device != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(device);
    }
    if (allocator != VK_NULL_HANDLE) {
        vmaDestroyAllocator(allocator);
        allocator = VK_NULL_HANDLE;
    }
    if (command_pool != VK_NULL_HANDLE) {
        vkDestroyCommandPool(device, command_pool, nullptr);
        command_pool = VK_NULL_HANDLE;
    }
    if (device != VK_NULL_HANDLE) {
        vkDestroyDevice(device, nullptr);
        device = VK_NULL_HANDLE;
    }
    if (debug_messenger != VK_NULL_HANDLE && vkDestroyDebugUtilsMessengerEXT) {
        vkDestroyDebugUtilsMessengerEXT(instance, debug_messenger, nullptr);
        debug_messenger = VK_NULL_HANDLE;
    }
    if (instance != VK_NULL_HANDLE) {
        vkDestroyInstance(instance, nullptr);
        instance = VK_NULL_HANDLE;
    }
}

VkCommandBuffer VulkanContext::begin_single_time_commands() const {
    VkCommandBufferAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    ai.commandPool = command_pool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    vk_check(vkAllocateCommandBuffers(device, &ai, &cmd), "vkAllocateCommandBuffers");

    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vk_check(vkBeginCommandBuffer(cmd, &bi), "vkBeginCommandBuffer");
    return cmd;
}

void VulkanContext::end_single_time_commands(VkCommandBuffer cmd) const {
    vk_check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer");
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    vk_check(vkQueueSubmit(graphics_queue, 1, &si, VK_NULL_HANDLE), "vkQueueSubmit");
    vk_check(vkQueueWaitIdle(graphics_queue), "vkQueueWaitIdle");
    vkFreeCommandBuffers(device, command_pool, 1, &cmd);
}

AllocatedBuffer create_buffer(
    const VulkanContext& ctx,
    VkDeviceSize size,
    VkBufferUsageFlags usage,
    VmaMemoryUsage mem_usage,
    VmaAllocationCreateFlags alloc_flags
) {
    AllocatedBuffer out{};
    out.size = (size == 0) ? 16 : size;

    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = out.size;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo aci{};
    aci.usage = mem_usage;
    aci.flags = alloc_flags;

    vk_check(vmaCreateBuffer(ctx.allocator, &bci, &aci, &out.buffer, &out.allocation, nullptr), "vmaCreateBuffer");

    if ((usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) != 0) {
        VkBufferDeviceAddressInfo bdai{};
        bdai.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
        bdai.buffer = out.buffer;
        out.device_address = vkGetBufferDeviceAddress(ctx.device, &bdai);
    }
    return out;
}

void destroy_buffer(const VulkanContext& ctx, AllocatedBuffer& buf) {
    if (buf.buffer != VK_NULL_HANDLE) {
        vmaDestroyBuffer(ctx.allocator, buf.buffer, buf.allocation);
        buf.buffer = VK_NULL_HANDLE;
        buf.allocation = VK_NULL_HANDLE;
        buf.size = 0;
        buf.device_address = 0;
    }
}

AllocatedBuffer upload_device_buffer(
    const VulkanContext& ctx,
    const void* data,
    VkDeviceSize size,
    VkBufferUsageFlags usage
) {
    const VkDeviceSize actual_sz = (size == 0) ? 16 : size;
    AllocatedBuffer staging = create_buffer(
        ctx, actual_sz, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VMA_MEMORY_USAGE_AUTO, VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT
    );
    if (data && size > 0) {
        void* mapped = nullptr;
        vk_check(vmaMapMemory(ctx.allocator, staging.allocation, &mapped), "vmaMapMemory");
        std::memcpy(mapped, data, static_cast<size_t>(size));
        vmaUnmapMemory(ctx.allocator, staging.allocation);
    }

    AllocatedBuffer dev = create_buffer(
        ctx, actual_sz, usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE
    );

    VkCommandBuffer cmd = ctx.begin_single_time_commands();
    VkBufferCopy copy{};
    copy.size = actual_sz;
    vkCmdCopyBuffer(cmd, staging.buffer, dev.buffer, 1, &copy);
    ctx.end_single_time_commands(cmd);

    destroy_buffer(ctx, staging);
    return dev;
}

AllocatedImage create_image_2d(
    const VulkanContext& ctx,
    uint32_t width,
    uint32_t height,
    VkFormat format,
    VkImageUsageFlags usage
) {
    AllocatedImage out{};
    out.width = width;
    out.height = height;
    out.format = format;

    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = format;
    ici.extent = {width, height, 1};
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = usage;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VmaAllocationCreateInfo aci{};
    aci.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    vk_check(vmaCreateImage(ctx.allocator, &ici, &aci, &out.image, &out.allocation, nullptr), "vmaCreateImage");

    VkImageViewCreateInfo ivci{};
    ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivci.image = out.image;
    ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    ivci.format = format;
    ivci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    ivci.subresourceRange.levelCount = 1;
    ivci.subresourceRange.layerCount = 1;
    vk_check(vkCreateImageView(ctx.device, &ivci, nullptr, &out.view), "vkCreateImageView");
    return out;
}

void destroy_image(const VulkanContext& ctx, AllocatedImage& img) {
    if (img.view != VK_NULL_HANDLE) {
        vkDestroyImageView(ctx.device, img.view, nullptr);
        img.view = VK_NULL_HANDLE;
    }
    if (img.image != VK_NULL_HANDLE) {
        vmaDestroyImage(ctx.allocator, img.image, img.allocation);
        img.image = VK_NULL_HANDLE;
        img.allocation = VK_NULL_HANDLE;
    }
}

void transition_image_layout(
    VkCommandBuffer cmd,
    VkImage image,
    VkImageLayout old_layout,
    VkImageLayout new_layout,
    VkPipelineStageFlags2 src_stage,
    VkAccessFlags2 src_access,
    VkPipelineStageFlags2 dst_stage,
    VkAccessFlags2 dst_access
) {
    VkImageMemoryBarrier2 barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    barrier.srcStageMask = src_stage;
    barrier.srcAccessMask = src_access;
    barrier.dstStageMask = dst_stage;
    barrier.dstAccessMask = dst_access;
    barrier.oldLayout = old_layout;
    barrier.newLayout = new_layout;
    barrier.image = image;
    barrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    barrier.subresourceRange.levelCount = 1;
    barrier.subresourceRange.layerCount = 1;

    VkDependencyInfo dep{};
    dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dep.imageMemoryBarrierCount = 1;
    dep.pImageMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(cmd, &dep);
}

AllocatedImage upload_texture_2d(
    const VulkanContext& ctx,
    uint32_t width,
    uint32_t height,
    VkFormat format,
    const void* data,
    VkDeviceSize byte_size
) {
    AllocatedBuffer staging = create_buffer(
        ctx, byte_size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VMA_MEMORY_USAGE_AUTO, VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT
    );
    void* mapped = nullptr;
    vk_check(vmaMapMemory(ctx.allocator, staging.allocation, &mapped), "vmaMapMemory");
    std::memcpy(mapped, data, static_cast<size_t>(byte_size));
    vmaUnmapMemory(ctx.allocator, staging.allocation);

    AllocatedImage img = create_image_2d(
        ctx, width, height, format, VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT
    );

    VkCommandBuffer cmd = ctx.begin_single_time_commands();
    transition_image_layout(
        cmd, img.image,
        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        VK_PIPELINE_STAGE_2_NONE, 0,
        VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT
    );

    VkBufferImageCopy region{};
    region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    region.imageSubresource.layerCount = 1;
    region.imageExtent = {width, height, 1};
    vkCmdCopyBufferToImage(cmd, staging.buffer, img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

    transition_image_layout(
        cmd, img.image,
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT
    );
    ctx.end_single_time_commands(cmd);

    destroy_buffer(ctx, staging);
    return img;
}

}  // namespace facet
