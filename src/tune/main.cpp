#include "kettle/hardware.hpp"
#include "kettle/toml_writer.hpp"
#include "kettle/trueline.hpp"

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>

namespace {

void print_usage(const char* argv0) {
    std::cout
        << "Usage: " << argv0 << " [options]\n"
        << "  --out <path|->         Write generated kettle.toml to path (or stdout for '-')\n"
        << "  --preset-name <name>   Tag generated config with a preset name\n"
        << "  --coexist              Reserve housekeeping CPUs & RAM headroom for GPU server (default)\n"
        << "  --no-coexist           Use all physical cores and relaxed RAM headroom\n"
        << "  --thermal-abort <C>    Abort sweep immediately if package temp >= C (default: 82.0)\n"
        << "  --quick                Smaller buffers and fewer iterations for fast smoke runs\n"
        << "  --no-bench             Probe hardware only (skip STREAM / FMA / barrier benchmarks)\n"
        << "  --help                 Show this help message\n";
}

} // namespace

int main(int argc, char** argv) {
    std::string out_path;
    std::string preset_name;
    bool coexist = true;
    kettle::TrueLineOptions opts;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--out" && i + 1 < argc) {
            out_path = argv[++i];
        } else if (arg == "--preset-name" && i + 1 < argc) {
            preset_name = argv[++i];
        } else if (arg == "--coexist") {
            coexist = true;
        } else if (arg == "--no-coexist") {
            coexist = false;
        } else if (arg == "--thermal-abort" && i + 1 < argc) {
            opts.thermal_abort_c = std::stod(argv[++i]);
        } else if (arg == "--quick") {
            opts.quick = true;
        } else if (arg == "--no-bench") {
            opts.run_benchmarks = false;
        } else if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::cerr << "Unknown option: " << arg << "\n";
            print_usage(argv[0]);
            return 1;
        }
    }

    auto hw = kettle::probe_hardware(coexist);
    auto tl = kettle::run_trueline_sweep(hw, opts);

    std::cout << kettle::render_trueline_summary(hw, tl);

    if (!out_path.empty()) {
        std::string toml = kettle::render_kettle_toml(hw, tl, preset_name, opts.thermal_abort_c);
        if (out_path == "-") {
            std::cout << "\n" << toml;
        } else {
            std::ofstream ofs(out_path);
            if (!ofs) {
                std::cerr << "Failed to write config: " << out_path << "\n";
                return 1;
            }
            ofs << toml;
            std::cout << "\nWrote config to " << out_path << "\n";
        }
    }

    return tl.thermal_aborted ? 2 : 0;
}
