#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace facet {

constexpr uint32_t FACET_VERSION = 1;
constexpr uint32_t FACET_HEADER_BYTES = 64;
constexpr uint32_t FACET_META_BASE_BYTES = 32;

constexpr uint32_t MODEL_TYPE_FOURIER_MLP     = 1;
constexpr uint32_t MODEL_TYPE_SIREN           = 2;
constexpr uint32_t MODEL_TYPE_LOCAL_RBF       = 3;
constexpr uint32_t MODEL_TYPE_GRID_KAN        = 4;
constexpr uint32_t MODEL_TYPE_MULTISCALE_GRID = 5;
constexpr uint32_t MODEL_TYPE_HASH_GRID       = 6;

constexpr uint32_t FLAG_OPENGL_NORMAL  = 0x1u;
constexpr uint32_t FLAG_VKIMAGE_UNORM  = 0x2u;
constexpr uint32_t FLAG_STE_ENABLED    = 0x4u;
constexpr uint32_t FLAG_HAS_UNORM_META = 0x8u;

#pragma pack(push, 1)
struct FacetHeader {
    char magic[4];
    uint32_t version;
    uint32_t model_type;
    uint32_t loss_tag;
    uint32_t width;
    uint32_t height;
    uint32_t total_bytes;
    uint32_t flags;
    uint32_t meta_offset;
    uint32_t meta_size;
    uint32_t grid_offset;
    uint32_t grid_size;
    uint32_t decoder_offset;
    uint32_t decoder_size;
    uint32_t crc32;
    uint32_t reserved;
};

struct ModelMetaBase {
    uint32_t num_levels;
    uint32_t channels_per_lv;
    uint32_t mlp_in_dim;
    uint32_t mlp_hidden_dim;
    uint32_t mlp_num_hidden;
    uint32_t mlp_out_dim;
    uint32_t extra_u32_0;
    uint32_t extra_u32_1;
};
#pragma pack(pop)

static_assert(sizeof(FacetHeader) == 64, "FacetHeader must be exactly 64 bytes (IR-01)");
static_assert(sizeof(ModelMetaBase) == 32, "ModelMetaBase must be exactly 32 bytes (LLD v1.2)");

struct FacetAsset {
    FacetHeader header{};
    ModelMetaBase meta{};
    std::vector<uint32_t> level_res;
    std::vector<float> unorm_scale;
    std::vector<float> unorm_bias;
    std::vector<uint8_t> grid_bytes;
    std::vector<uint8_t> decoder_bytes;
};

uint32_t compute_ieee_crc32(const uint8_t* data, size_t len);
FacetAsset load_facet_file(const std::string& path);
const char* model_type_name(uint32_t model_type);

}  // namespace facet
