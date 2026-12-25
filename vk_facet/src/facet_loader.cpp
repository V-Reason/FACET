#include "facet_loader.hpp"

#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace facet {

namespace {
inline uint32_t align16(uint32_t n) {
    return (n + 15u) & ~15u;
}
}  // namespace

uint32_t compute_ieee_crc32(const uint8_t* data, size_t len) {
    static uint32_t table[256];
    static bool initialized = false;
    if (!initialized) {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            }
            table[i] = c;
        }
        initialized = true;
    }
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc = table[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
    }
    return crc ^ 0xFFFFFFFFu;
}

const char* model_type_name(uint32_t model_type) {
    switch (model_type) {
        case MODEL_TYPE_FOURIER_MLP:     return "Fourier-MLP";
        case MODEL_TYPE_SIREN:           return "SIREN";
        case MODEL_TYPE_LOCAL_RBF:       return "Local 2D-RBF";
        case MODEL_TYPE_GRID_KAN:        return "Grid-KAN";
        case MODEL_TYPE_MULTISCALE_GRID: return "Multi-Scale Grid";
        case MODEL_TYPE_HASH_GRID:       return "HashGrid";
        default:                         return "Unknown";
    }
}

FacetAsset load_facet_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        throw std::runtime_error("[FACET_ERROR] Cannot open .facet file: " + path);
    }
    std::streamsize sz = ifs.tellg();
    if (sz < static_cast<std::streamsize>(FACET_HEADER_BYTES)) {
        throw std::runtime_error("[FACET_ERROR] File smaller than 64-byte header: " + path);
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> raw(static_cast<size_t>(sz));
    if (!ifs.read(reinterpret_cast<char*>(raw.data()), sz)) {
        throw std::runtime_error("[FACET_ERROR] Failed reading .facet bytes: " + path);
    }

    FacetAsset asset;
    std::memcpy(&asset.header, raw.data(), FACET_HEADER_BYTES);
    const auto& h = asset.header;

    if (std::memcmp(h.magic, "FCT1", 4) != 0) {
        throw std::runtime_error("[FACET_ERROR] Invalid magic (expected 'FCT1')");
    }
    if (h.version != FACET_VERSION) {
        throw std::runtime_error("[FACET_ERROR] Unsupported .facet version: " + std::to_string(h.version));
    }
    if (h.reserved != 0) {
        throw std::runtime_error("[FACET_ERROR] Non-zero reserved field: " + std::to_string(h.reserved));
    }
    if (h.model_type < MODEL_TYPE_FOURIER_MLP || h.model_type > MODEL_TYPE_HASH_GRID) {
        throw std::runtime_error("[FACET_ERROR] Unknown model_type: " + std::to_string(h.model_type));
    }
    if (static_cast<size_t>(h.total_bytes) != raw.size()) {
        throw std::runtime_error(
            "[FACET_ERROR] Header total_bytes (" + std::to_string(h.total_bytes) +
            ") != actual file size (" + std::to_string(raw.size()) + ")"
        );
    }
    if (h.meta_offset != FACET_HEADER_BYTES) {
        throw std::runtime_error("[FACET_ERROR] meta_offset must be 64, got " + std::to_string(h.meta_offset));
    }
    if ((h.meta_offset & 15u) || (h.grid_offset & 15u) || (h.decoder_offset & 15u)) {
        throw std::runtime_error("[FACET_ERROR] Section offsets must be 16-byte aligned");
    }

    const uint64_t exp_grid_off = align16(h.meta_offset + h.meta_size);
    const uint64_t exp_dec_off  = align16(static_cast<uint32_t>(exp_grid_off) + h.grid_size);
    const uint64_t exp_total    = align16(static_cast<uint32_t>(exp_dec_off) + h.decoder_size);
    if (h.grid_offset != exp_grid_off || h.decoder_offset != exp_dec_off || h.total_bytes != exp_total) {
        throw std::runtime_error("[FACET_ERROR] Section offset/size layout mismatch or out-of-bounds");
    }
    if (static_cast<uint64_t>(h.meta_offset) + h.meta_size > raw.size() ||
        static_cast<uint64_t>(h.grid_offset) + h.grid_size > raw.size() ||
        static_cast<uint64_t>(h.decoder_offset) + h.decoder_size > raw.size()) {
        throw std::runtime_error("[FACET_ERROR] Section range exceeds file bounds");
    }

    const uint32_t calc_crc = compute_ieee_crc32(raw.data() + FACET_HEADER_BYTES, raw.size() - FACET_HEADER_BYTES);
    if (calc_crc != h.crc32) {
        std::ostringstream oss;
        oss << "[FACET_ERROR] CRC32 mismatch: computed 0x" << std::hex << std::uppercase
            << std::setw(8) << std::setfill('0') << calc_crc
            << " != header 0x" << std::setw(8) << h.crc32;
        throw std::runtime_error(oss.str());
    }

    if (h.meta_size < FACET_META_BASE_BYTES) {
        throw std::runtime_error("[FACET_ERROR] meta_size < 32B ModelMetaBase");
    }
    std::memcpy(&asset.meta, raw.data() + h.meta_offset, FACET_META_BASE_BYTES);

    size_t cursor = h.meta_offset + FACET_META_BASE_BYTES;
    const size_t meta_end = h.meta_offset + h.meta_size;

    if (asset.meta.num_levels > 0) {
        const size_t res_bytes = static_cast<size_t>(asset.meta.num_levels) * sizeof(uint32_t);
        if (cursor + res_bytes > meta_end) {
            throw std::runtime_error("[FACET_ERROR] Truncated level_res in meta section");
        }
        asset.level_res.resize(asset.meta.num_levels);
        std::memcpy(asset.level_res.data(), raw.data() + cursor, res_bytes);
        cursor += res_bytes;
    }

    if ((h.flags & FLAG_HAS_UNORM_META) != 0u) {
        const size_t n_floats = static_cast<size_t>(asset.meta.num_levels) * asset.meta.channels_per_lv;
        const size_t arr_bytes = n_floats * sizeof(float);
        if (cursor + 2 * arr_bytes != meta_end) {
            throw std::runtime_error("[FACET_ERROR] UNORM scale/bias meta byte size mismatch");
        }
        asset.unorm_scale.resize(n_floats);
        asset.unorm_bias.resize(n_floats);
        std::memcpy(asset.unorm_scale.data(), raw.data() + cursor, arr_bytes);
        cursor += arr_bytes;
        std::memcpy(asset.unorm_bias.data(), raw.data() + cursor, arr_bytes);
        cursor += arr_bytes;
    } else if (cursor != meta_end) {
        throw std::runtime_error("[FACET_ERROR] Unexpected trailing bytes in meta section");
    }

    asset.grid_bytes.assign(raw.begin() + h.grid_offset, raw.begin() + h.grid_offset + h.grid_size);
    asset.decoder_bytes.assign(raw.begin() + h.decoder_offset, raw.begin() + h.decoder_offset + h.decoder_size);
    return asset;
}

}  // namespace facet
