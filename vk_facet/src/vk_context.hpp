#pragma once

#include <volk.h>
#include <vk_mem_alloc.h>

#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

namespace facet {

struct CoopVecSupportInfo {
    bool extension_present = false;
    bool feature_enabled = false;
    bool fragment_stage_supported = false;
    bool fp16_inference_supported = false;
    uint32_t max_components = 0;
    uint32_t preferred_out_pad = 16; // 8 or 16 depending on driver capabilities
    std::vector<VkCooperativeVectorPropertiesNV> properties;
};

struct VulkanContext {
    VkInstance instance = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT debug_messenger = VK_NULL_HANDLE;
    VkPhysicalDevice physical_device = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue graphics_queue = VK_NULL_HANDLE;
    uint32_t graphics_queue_family = 0;
    VkCommandPool command_pool = VK_NULL_HANDLE;
    VmaAllocator allocator = VK_NULL_HANDLE;

    std::string device_name;
    uint32_t api_version = 0;
    float timestamp_period_ns = 1.0f;
    bool supports_bc = false;
    bool supports_astc = false;
    bool validation_enabled = false;
    CoopVecSupportInfo coopvec{};
    PFN_vkGetPhysicalDeviceCooperativeVectorPropertiesNV pfnGetPhysicalDeviceCooperativeVectorPropertiesNV = nullptr;
    PFN_vkConvertCooperativeVectorMatrixNV pfnConvertCooperativeVectorMatrixNV = nullptr;
    PFN_vkCmdConvertCooperativeVectorMatrixNV pfnCmdConvertCooperativeVectorMatrixNV = nullptr;
    std::atomic<uint32_t> validation_error_count{0};

    void init(bool enable_validation, bool force_disable_coopvec = false);
    void destroy();

    VkCommandBuffer begin_single_time_commands() const;
    void end_single_time_commands(VkCommandBuffer cmd) const;
};

struct AllocatedBuffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    VkDeviceAddress device_address = 0;
};

struct AllocatedImage {
    VkImage image = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t width = 0;
    uint32_t height = 0;
};

AllocatedBuffer create_buffer(
    const VulkanContext& ctx,
    VkDeviceSize size,
    VkBufferUsageFlags usage,
    VmaMemoryUsage mem_usage,
    VmaAllocationCreateFlags alloc_flags = 0
);
void destroy_buffer(const VulkanContext& ctx, AllocatedBuffer& buf);

AllocatedBuffer upload_device_buffer(
    const VulkanContext& ctx,
    const void* data,
    VkDeviceSize size,
    VkBufferUsageFlags usage
);

AllocatedImage create_image_2d(
    const VulkanContext& ctx,
    uint32_t width,
    uint32_t height,
    VkFormat format,
    VkImageUsageFlags usage
);
void destroy_image(const VulkanContext& ctx, AllocatedImage& img);

AllocatedImage upload_texture_2d(
    const VulkanContext& ctx,
    uint32_t width,
    uint32_t height,
    VkFormat format,
    const void* data,
    VkDeviceSize byte_size
);

void transition_image_layout(
    VkCommandBuffer cmd,
    VkImage image,
    VkImageLayout old_layout,
    VkImageLayout new_layout,
    VkPipelineStageFlags2 src_stage,
    VkAccessFlags2 src_access,
    VkPipelineStageFlags2 dst_stage,
    VkAccessFlags2 dst_access
);

void vk_check(VkResult res, const char* expr);

}  // namespace facet
