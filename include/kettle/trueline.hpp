#pragma once

#include "kettle/hardware.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace kettle {

struct StreamPoint {
    std::string label;
    std::vector<int> cpu_ids;
    bool use_hugepages = true;
    double read_gbps = 0.0;
    double triad_nt_gbps = 0.0;
    double triad_gbps = 0.0;
    double copy_gbps = 0.0;
    double temp_after_c = -1.0;
};

struct PeComputeRatio {
    bool measured = false;
    double pcore_gflops = 0.0;
    double ecore_gflops = 0.0;
    double p_to_e_ratio = 1.0;
};

struct BarrierBench {
    double spin_pause_ns = 0.0;
    double waitpkg_tpause_ns = -1.0;
    double cv_futex_ns = 0.0;
    std::string recommended_barrier = "pause";
};

struct TrueLineOptions {
    bool quick = false;
    bool run_benchmarks = true;
    double thermal_abort_c = 82.0;
    size_t array_mib = 64;
    int iterations = 5;
};

struct TrueLineReport {
    std::vector<StreamPoint> stream_points;
    double peak_dram_gbps = 0.0;
    double peak_read_gbps = 0.0;
    double peak_triad_nt_gbps = 0.0;
    double thp_speedup_pct = 0.0;
    std::vector<int> optimal_decode_cpus;
    std::vector<int> optimal_prefill_cpus;
    PeComputeRatio pe_ratio;
    BarrierBench barrier;
    bool thermal_aborted = false;
    double peak_observed_temp_c = -1.0;
    std::string thermal_abort_reason;

    double effective_roof_gbps() const {
        return (peak_read_gbps > peak_dram_gbps) ? peak_read_gbps : peak_dram_gbps;
    }
    double est_moe_3b_q3_tps() const { return effective_roof_gbps() * 0.85 / 1.15; }
    double est_dense_8b_q3_tps() const { return effective_roof_gbps() * 0.85 / 3.40; }
    double est_dense_30b_q4_tps() const { return effective_roof_gbps() * 0.85 / 15.0; }
};

std::vector<int> select_optimal_decode_cpus(const std::vector<StreamPoint>& points,
                                            double knee_fraction = 0.96,
                                            size_t min_threads = 1);

TrueLineReport run_trueline_sweep(const HardwareProfile& hw, const TrueLineOptions& opts);

} // namespace kettle
