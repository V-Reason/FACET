#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace facet {

enum class DdsFormatKind {
    BC7_SRGB,  // 148B DX10 header (dxgi=98 BC7_UNORM), forced to VK_FORMAT_BC7_SRGB_BLOCK
    BC5_UNORM, // 128B Legacy DX9 ATI2 -> VK_FORMAT_BC5_UNORM_BLOCK
    BC4_UNORM, // 128B Legacy DX9 ATI1 -> VK_FORMAT_BC4_UNORM_BLOCK
};

struct DdsImage {
    uint32_t width = 0;
    uint32_t height = 0;
    DdsFormatKind format = DdsFormatKind::BC7_SRGB;
    std::vector<uint8_t> data; // Top mip (mip 0) compressed block payload
};

// Load mixed-header Compressonator DDS per ADR-002 / PH1-02 contract.
DdsImage load_dds_file(const std::string& path, DdsFormatKind expected_format);

}  // namespace facet
