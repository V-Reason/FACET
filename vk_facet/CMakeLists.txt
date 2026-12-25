cmake_minimum_required(VERSION 3.24)
project(vk_facet LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Locate Vulkan SDK 1.4+ (includes slangc.exe and Vulkan 1.4 headers with VK_NV_cooperative_vector)
find_package(Vulkan REQUIRED)
if(DEFINED ENV{VULKAN_SDK})
    set(VULKAN_SDK_ROOT "$ENV{VULKAN_SDK}")
else()
    get_filename_component(VULKAN_SDK_ROOT "${Vulkan_INCLUDE_DIRS}/.." ABSOLUTE)
endif()

find_program(SLANGC_EXECUTABLE NAMES slangc slangc.exe HINTS "${VULKAN_SDK_ROOT}/Bin" REQUIRED)
message(STATUS "FACET Vulkan SDK: ${VULKAN_SDK_ROOT}")
message(STATUS "FACET slangc:     ${SLANGC_EXECUTABLE}")

include(FetchContent)
set(FETCHCONTENT_QUIET OFF)

# 1. Volk (meta-loader for Vulkan 1.4 + VK_NV_cooperative_vector function pointers)
FetchContent_Declare(
    volk
    GIT_REPOSITORY https://github.com/zeux/volk.git
    GIT_TAG vulkan-sdk-1.4.304.0
    GIT_SHALLOW TRUE
)
set(VOLK_STATIC_DEFINES VK_USE_PLATFORM_WIN32_KHR CACHE STRING "" FORCE)
FetchContent_MakeAvailable(volk)

# 2. vk-bootstrap (headless Vulkan 1.4 instance & device bootstrapper)
FetchContent_Declare(
    vk-bootstrap
    GIT_REPOSITORY https://github.com/charles-lunarg/vk-bootstrap.git
    GIT_TAG v1.4.307
    GIT_SHALLOW TRUE
)
FetchContent_MakeAvailable(vk-bootstrap)

# 3. Vulkan Memory Allocator (VMA)
FetchContent_Declare(
    vma
    GIT_REPOSITORY https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator.git
    GIT_TAG v3.2.1
    GIT_SHALLOW TRUE
)
FetchContent_MakeAvailable(vma)

# 4. nlohmann/json (lightweight official release archive ~135 KB, avoids cloning full test repo)
FetchContent_Declare(
    nlohmann_json
    URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_MakeAvailable(nlohmann_json)

# -----------------------------------------------------------------------------
# Slang -> SPIR-V 1.6 Shader Compilation Rules (Zero Warnings, Pre-Specialized)
# -----------------------------------------------------------------------------
set(SHADER_SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/shaders")
set(SHADER_OUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/shaders")
file(MAKE_DIRECTORY "${SHADER_OUT_DIR}")

set(ALL_SPV_FILES "")
set(COMMON_SHADER_DEPS "${SHADER_SRC_DIR}/common_ggx.slang")

function(add_slang_spv OUT_NAME SRC_FILE ENTRY STAGE PROFILE)
    set(EXTRA_DEFINES ${ARGN})
    set(OUT_PATH "${SHADER_OUT_DIR}/${OUT_NAME}.spv")
    add_custom_command(
        OUTPUT "${OUT_PATH}"
        COMMAND "${SLANGC_EXECUTABLE}"
            "${SHADER_SRC_DIR}/${SRC_FILE}"
            -target spirv
            -profile "${PROFILE}"
            -entry "${ENTRY}"
            -stage "${STAGE}"
            ${EXTRA_DEFINES}
            -o "${OUT_PATH}"
        DEPENDS "${SHADER_SRC_DIR}/${SRC_FILE}" ${COMMON_SHADER_DEPS}
        COMMENT "Compiling Slang -> ${OUT_NAME}.spv"
        VERBATIM
    )
    list(APPEND ALL_SPV_FILES "${OUT_PATH}")
    set(ALL_SPV_FILES "${ALL_SPV_FILES}" PARENT_SCOPE)
endfunction()

# Vertex shader
add_slang_spv("fullscreen_vs" "fullscreen_vs.slang" "vertMain" "vertex" "spirv_1_6")

# Relit & Raw fragment shaders for non-templated models
foreach(ENTRY_PAIR "relit:fragRelit" "raw:fragRaw")
    string(REPLACE ":" ";" PAIR_LIST "${ENTRY_PAIR}")
    list(GET PAIR_LIST 0 SUF)
    list(GET PAIR_LIST 1 ENT)

    add_slang_spv("bcn_tmu_${SUF}"     "bcn_tmu.slang"     "${ENT}" "fragment" "spirv_1_6")
    add_slang_spv("fourier_mlp_${SUF}" "fourier_mlp.slang" "${ENT}" "fragment" "spirv_1_6")
    add_slang_spv("siren_${SUF}"       "siren.slang"       "${ENT}" "fragment" "spirv_1_6")
    add_slang_spv("local_rbf_${SUF}"   "local_rbf.slang"   "${ENT}" "fragment" "spirv_1_6")
    add_slang_spv("grid_kan_${SUF}"    "grid_kan.slang"    "${ENT}" "fragment" "spirv_1_6")

    # Multi-Scale Grid Scalar & CoopVec specialized for W in {16, 32, 64}
    foreach(W 16 32 64)
        add_slang_spv("multiscale_scalar_w${W}_${SUF}" "multiscale_scalar.slang" "${ENT}" "fragment" "spirv_1_6" "-DMLP_W=${W}")
        foreach(PAD 8 16)
            add_slang_spv("multiscale_coopvec_w${W}_p${PAD}_${SUF}" "multiscale_coopvec.slang" "${ENT}" "fragment" "spirv_1_6+spvCooperativeVectorNV" "-DMLP_W=${W}" "-DOUT_PAD=${PAD}")
        endforeach()
    endforeach()

    # HashGrid (P1) Scalar & CoopVec for W=32
    add_slang_spv("hashgrid_scalar_w32_${SUF}" "hashgrid_scalar.slang" "${ENT}" "fragment" "spirv_1_6" "-DMLP_W=32")
    foreach(PAD 8 16)
        add_slang_spv("hashgrid_coopvec_w32_p${PAD}_${SUF}" "hashgrid_coopvec.slang" "${ENT}" "fragment" "spirv_1_6+spvCooperativeVectorNV" "-DMLP_W=32" "-DOUT_PAD=${PAD}")
    endforeach()
endforeach()

add_custom_target(facet_shaders ALL DEPENDS ${ALL_SPV_FILES})

# -----------------------------------------------------------------------------
# vk_facet Executable
# -----------------------------------------------------------------------------
add_executable(vk_facet
    src/main.cpp
    src/vk_context.cpp
    src/facet_loader.cpp
    src/dds_loader.cpp
    src/coopvec_utils.cpp
    src/pipeline_runner.cpp
)
add_dependencies(vk_facet facet_shaders)

target_compile_definitions(vk_facet PRIVATE
    VK_NO_PROTOTYPES
    NOMINMAX
    WIN32_LEAN_AND_MEAN
    FACET_SHADER_DIR="${SHADER_OUT_DIR}"
)

if(MSVC)
    target_compile_options(vk_facet PRIVATE /W3 /EHsc /utf-8)
endif()

target_link_libraries(vk_facet PRIVATE
    Vulkan::Headers
    volk_headers
    vk-bootstrap::vk-bootstrap
    GPUOpen::VulkanMemoryAllocator
    nlohmann_json::nlohmann_json
)
