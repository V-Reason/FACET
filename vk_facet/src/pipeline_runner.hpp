#pragma once

#include "vk_context.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace facet {

struct AnalyticLightView {
    std::string view_id;
    std::string group;
    float view_dir[3];
    float light_dir[3];
    float irradiance[3];
};

struct RunConfig {
    std::string mode;          // parity | bench | bcn
    std::string input_path;    // .facet file or BCn dds_dir
    std::string lights_path;   // assets/lights_quant.json
    std::string exec_path;     // scalar | coopvec | tmu
    std::string out_dir;       // output directory
    uint32_t width = 1024;
    uint32_t height = 1024;
    uint32_t warmup_frames = 200;
    uint32_t bench_iters = 500;
    uint32_t tiles = 1;
    bool dump_raw = false;
    bool dump_relit = false;
    bool enable_validation = false;
    bool force_no_coopvec = false;
    bool probe_only = false;
};

struct BenchSummary {
    double p50_ms = 0.0;
    double p95_ms = 0.0;
    double iqr_ms = 0.0;
    double min_ms = 0.0;
    double max_ms = 0.0;
    double mean_ms = 0.0;
    uint32_t trimmed_samples = 0;
    uint32_t out_pad = 0;
    int64_t coopvec_extra_bytes = 0;
};

std::vector<AnalyticLightView> load_lights_json(const std::string& path);
void execute_facet_run(VulkanContext& ctx, const RunConfig& cfg);

}  // namespace facet
