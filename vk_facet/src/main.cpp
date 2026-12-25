#include "pipeline_runner.hpp"
#include "vk_context.hpp"

#include <nlohmann/json.hpp>

#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void print_usage() {
    std::cerr << "Usage: vk_facet --mode <parity|bench|bcn|probe> --input <path.facet|dds_dir>\n"
              << "                --lights <lights_quant.json> --exec <scalar|coopvec|tmu>\n"
              << "                --res <1024|1080p> [--dump-raw] [--dump-relit] [--validate]\n"
              << "                [--force-no-coopvec] [--warmup 200] [--iters 500] --out <dir>\n";
}

}  // namespace

int main(int argc, char** argv) {
    facet::RunConfig cfg{};
    try {
        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            auto next_val = [&]() -> std::string {
                if (i + 1 >= argc) {
                    throw std::runtime_error("[CLI_ERROR] Missing value for flag: " + arg);
                }
                return argv[++i];
            };

            if (arg == "--mode") {
                cfg.mode = next_val();
            } else if (arg == "--input") {
                cfg.input_path = next_val();
            } else if (arg == "--lights") {
                cfg.lights_path = next_val();
            } else if (arg == "--exec") {
                cfg.exec_path = next_val();
            } else if (arg == "--res") {
                std::string r = next_val();
                if (r == "1024") {
                    cfg.width = 1024;
                    cfg.height = 1024;
                } else if (r == "1080p") {
                    cfg.width = 1920;
                    cfg.height = 1080;
                } else {
                    throw std::runtime_error("[CLI_ERROR] Unsupported --res: " + r + " (use 1024 or 1080p)");
                }
            } else if (arg == "--out") {
                cfg.out_dir = next_val();
            } else if (arg == "--warmup") {
                cfg.warmup_frames = static_cast<uint32_t>(std::stoul(next_val()));
            } else if (arg == "--iters") {
                cfg.bench_iters = static_cast<uint32_t>(std::stoul(next_val()));
            } else if (arg == "--tiles") {
                cfg.tiles = std::max<uint32_t>(1u, static_cast<uint32_t>(std::stoul(next_val())));
            } else if (arg == "--dump-raw") {
                cfg.dump_raw = true;
            } else if (arg == "--dump-relit") {
                cfg.dump_relit = true;
            } else if (arg == "--validate") {
                cfg.enable_validation = true;
            } else if (arg == "--force-no-coopvec") {
                cfg.force_no_coopvec = true;
            } else if (arg == "--help" || arg == "-h") {
                print_usage();
                return 0;
            } else {
                throw std::runtime_error("[CLI_ERROR] Unknown argument: " + arg);
            }
        }

        if (cfg.mode.empty()) {
            print_usage();
            return 2;
        }

        facet::VulkanContext ctx{};
        ctx.init(cfg.enable_validation, cfg.force_no_coopvec);

        if (cfg.mode == "probe") {
            nlohmann::json info = {
                {"device_name", ctx.device_name},
                {"api_version_major", VK_API_VERSION_MAJOR(ctx.api_version)},
                {"api_version_minor", VK_API_VERSION_MINOR(ctx.api_version)},
                {"api_version_patch", VK_API_VERSION_PATCH(ctx.api_version)},
                {"timestamp_period_ns", ctx.timestamp_period_ns},
                {"supports_bc", ctx.supports_bc},
                {"supports_astc", ctx.supports_astc},
                {"coopvec_extension_present", ctx.coopvec.extension_present},
                {"coopvec_feature_enabled", ctx.coopvec.feature_enabled},
                {"coopvec_fragment_stage", ctx.coopvec.fragment_stage_supported},
                {"coopvec_fp16_inference", ctx.coopvec.fp16_inference_supported},
                {"coopvec_max_components", ctx.coopvec.max_components},
                {"coopvec_num_property_combos", ctx.coopvec.properties.size()},
                {"validation_errors", ctx.validation_error_count.load()}
            };
            if (!cfg.out_dir.empty()) {
                std::filesystem::create_directories(cfg.out_dir);
                std::ofstream ofs(std::filesystem::path(cfg.out_dir) / "device_probe.json");
                ofs << info.dump(2) << std::endl;
            }
            std::cout << info.dump(2) << std::endl;
            uint32_t verr = ctx.validation_error_count.load();
            ctx.destroy();
            return (verr == 0) ? 0 : 1;
        }

        if (cfg.input_path.empty() || cfg.lights_path.empty() || cfg.out_dir.empty() || cfg.exec_path.empty()) {
            ctx.destroy();
            throw std::runtime_error("[CLI_ERROR] --input, --lights, --exec, and --out are required.");
        }

        facet::execute_facet_run(ctx, cfg);

        const uint32_t verr = ctx.validation_error_count.load();
        ctx.destroy();

        if (cfg.enable_validation && verr > 0) {
            std::cerr << "[TC-P3-01 FAIL] Detected " << verr << " Vulkan Validation error(s)." << std::endl;
            return 3;
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }
}
