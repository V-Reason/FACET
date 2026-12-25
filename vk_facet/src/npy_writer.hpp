#pragma once

#include <cstdint>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace facet {

// Minimal dependency-free NumPy .npy v1.0 writer for lossless FP32 parity dumps.
inline void write_npy_f32(
    const std::string& path,
    const float* data,
    const std::vector<size_t>& shape
) {
    std::ostringstream oss;
    oss << "{'descr': '<f4', 'fortran_order': False, 'shape': (";
    for (size_t i = 0; i < shape.size(); ++i) {
        oss << shape[i];
        if (i + 1 < shape.size() || shape.size() == 1) {
            oss << ",";
        }
        if (i + 1 < shape.size()) {
            oss << " ";
        }
    }
    oss << "), }";
    std::string header = oss.str();

    // Pad header + magic(6) + ver(2) + hdr_len(2) + newline(1) to 64-byte alignment
    size_t preamble = 10;
    size_t unpadded = preamble + header.size() + 1;
    size_t pad = (64 - (unpadded % 64)) % 64;
    header.append(pad, ' ');
    header.push_back('\n');

    uint16_t hdr_len = static_cast<uint16_t>(header.size());
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        throw std::runtime_error("Failed to open output .npy file: " + path);
    }

    const unsigned char magic[8] = {0x93, 'N', 'U', 'M', 'P', 'Y', 0x01, 0x00};
    ofs.write(reinterpret_cast<const char*>(magic), 8);
    ofs.write(reinterpret_cast<const char*>(&hdr_len), 2);
    ofs.write(header.data(), static_cast<std::streamsize>(header.size()));

    size_t num_elems = 1;
    for (size_t d : shape) num_elems *= d;
    ofs.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(num_elems * sizeof(float)));
    if (!ofs) {
        throw std::runtime_error("Failed to write float32 payload to: " + path);
    }
}

}  // namespace facet
