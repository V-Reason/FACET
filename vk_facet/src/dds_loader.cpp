#include "dds_loader.hpp"

#include <cstring>
#include <fstream>
#include <stdexcept>

namespace facet {

namespace {

inline uint32_t read_u32_le(const uint8_t* p) {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(uint32_t));
    return v;
}

inline size_t expected_mip0_bytes(uint32_t width, uint32_t height, DdsFormatKind fmt) {
    const size_t bx = (width + 3u) / 4u;
    const size_t by = (height + 3u) / 4u;
    const size_t bytes_per_block = (fmt == DdsFormatKind::BC4_UNORM) ? 8u : 16u;
    return bx * by * bytes_per_block;
}

}  // namespace

DdsImage load_dds_file(const std::string& path, DdsFormatKind expected_format) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        throw std::runtime_error("[DDS_ERROR] Cannot open DDS file: " + path);
    }
    const std::streamsize sz = ifs.tellg();
    if (sz < 128) {
        throw std::runtime_error("[DDS_ERROR] DDS file smaller than 128B header: " + path);
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> raw(static_cast<size_t>(sz));
    if (!ifs.read(reinterpret_cast<char*>(raw.data()), sz)) {
        throw std::runtime_error("[DDS_ERROR] Failed reading DDS bytes: " + path);
    }

    if (std::memcmp(raw.data(), "DDS ", 4) != 0) {
        throw std::runtime_error("[DDS_ERROR] Missing 'DDS ' magic in: " + path);
    }
    const uint32_t header_size = read_u32_le(raw.data() + 4);
    if (header_size != 124u) {
        throw std::runtime_error("[DDS_ERROR] Invalid DDS_HEADER.dwSize != 124 in: " + path);
    }

    const uint32_t height = read_u32_le(raw.data() + 12);
    const uint32_t width  = read_u32_le(raw.data() + 16);
    const char* fourcc    = reinterpret_cast<const char*>(raw.data() + 84);

    size_t payload_offset = 128;
    if (expected_format == DdsFormatKind::BC7_SRGB) {
        if (std::memcmp(fourcc, "DX10", 4) != 0 || raw.size() < 148) {
            throw std::runtime_error("[DDS_ERROR] Expected 148B DX10 BC7 DDS header in: " + path);
        }
        const uint32_t dxgi = read_u32_le(raw.data() + 128);
        // DXGI_FORMAT_BC7_UNORM = 98, DXGI_FORMAT_BC7_UNORM_SRGB = 99
        if (dxgi != 98u && dxgi != 99u) {
            throw std::runtime_error("[DDS_ERROR] Unexpected DXGI format for BC7 (" + std::to_string(dxgi) + "): " + path);
        }
        payload_offset = 148;
    } else if (expected_format == DdsFormatKind::BC5_UNORM) {
        if (std::memcmp(fourcc, "ATI2", 4) == 0) {
            payload_offset = 128;
        } else if (std::memcmp(fourcc, "DX10", 4) == 0 && raw.size() >= 148) {
            payload_offset = 148;
        } else {
            throw std::runtime_error("[DDS_ERROR] Expected ATI2/DX10 BC5 DDS header in: " + path);
        }
    } else if (expected_format == DdsFormatKind::BC4_UNORM) {
        if (std::memcmp(fourcc, "ATI1", 4) == 0) {
            payload_offset = 128;
        } else if (std::memcmp(fourcc, "DX10", 4) == 0 && raw.size() >= 148) {
            payload_offset = 148;
        } else {
            throw std::runtime_error("[DDS_ERROR] Expected ATI1/DX10 BC4 DDS header in: " + path);
        }
    }

    const size_t mip0_bytes = expected_mip0_bytes(width, height, expected_format);
    if (payload_offset + mip0_bytes > raw.size()) {
        throw std::runtime_error("[DDS_ERROR] Truncated DDS mip0 payload in: " + path);
    }

    DdsImage img;
    img.width = width;
    img.height = height;
    img.format = expected_format;
    img.data.assign(raw.begin() + payload_offset, raw.begin() + payload_offset + mip0_bytes);
    return img;
}

}  // namespace facet
