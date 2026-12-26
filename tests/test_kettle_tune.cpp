#include "kettle/hardware.hpp"
#include "kettle/toml_writer.hpp"
#include "kettle/trueline.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>

namespace {

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "TEST FAILED at line " << line << ": " << expr << "\n";
        std::exit(1);
    }
}

#define KETTLE_CHECK(expr) check((expr), #expr, __LINE__)

kettle::HardwareProfile make_13900kf() {
    kettle::HardwareProfile hw;
    hw.hostname = "raptorlake-ddr4";
    hw.os_name = "linux";
    hw.arch = "x86_64";
    hw.cpu_model = "13th Gen Intel(R) Core(TM) i9-13900KF";
    hw.is_hybrid = true;
    hw.physical_p_count = 8;
    hw.physical_e_count = 16;
    hw.logical_count = 32;
    hw.isa.sse42 = hw.isa.avx = hw.isa.avx2 = hw.isa.fma = hw.isa.f16c = true;
    hw.isa.bmi1 = hw.isa.bmi2 = hw.isa.avx_vnni = hw.isa.gfni = hw.isa.waitpkg = true;
    hw.cache.l1d_per_pcore_bytes = 48 * 1024;
    hw.cache.l1d_per_ecore_bytes = 32 * 1024;
    hw.cache.l2_per_pcore_bytes = 2 * 1024 * 1024;
    hw.cache.l2_per_ecore_cluster_bytes = 4 * 1024 * 1024;
    hw.cache.l3_total_bytes = 36 * 1024 * 1024;
    hw.cache.total_on_die_sram_bytes = 68 * 1024 * 1024;
    hw.coexist.ram_total_gib = 30.0;
    hw.coexist.ram_available_gib = 17.1;
    hw.coexist.gpu_server_detected = true;
    hw.coexist.detected_gpu_process = "llama-server";

    for (int p = 0; p < 8; ++p) {
        hw.cpus.push_back({p * 2, p, 0, 5800000, kettle::CoreKind::Performance, true});
        hw.cpus.push_back({p * 2 + 1, p, 0, 5800000, kettle::CoreKind::Performance, false});
    }
    for (int e = 0; e < 16; ++e) {
        hw.cpus.push_back({16 + e, 8 + e, 0, 4300000, kettle::CoreKind::Efficiency, true});
    }
    return hw;
}

kettle::HardwareProfile make_10900() {
    kettle::HardwareProfile hw;
    hw.hostname = "cometlake-ddr4";
    hw.os_name = "linux";
    hw.arch = "x86_64";
    hw.cpu_model = "Intel(R) Core(TM) i9-10900 CPU @ 2.80GHz";
    hw.is_hybrid = false;
    hw.physical_p_count = 10;
    hw.physical_e_count = 0;
    hw.logical_count = 20;
    hw.isa.sse42 = hw.isa.avx = hw.isa.avx2 = hw.isa.fma = hw.isa.f16c = true;
    hw.isa.bmi1 = hw.isa.bmi2 = true;
    for (int c = 0; c < 10; ++c) {
        hw.cpus.push_back({c, c, 0, 5200000, kettle::CoreKind::Performance, true});
        hw.cpus.push_back({c + 10, c, 0, 5200000, kettle::CoreKind::Performance, false});
    }
    return hw;
}

void test_cpu_mask_and_list_formatting() {
    std::vector<int> p_ids = {0, 2, 4, 6, 8, 10, 12, 14};
    KETTLE_CHECK(kettle::HardwareProfile::format_cpu_mask_hex(p_ids) == "0x5555");
    KETTLE_CHECK(kettle::HardwareProfile::format_cpu_list(p_ids) == "0,2,4,6,8,10,12,14");
    KETTLE_CHECK(kettle::HardwareProfile::format_cpu_list({16, 17, 18, 19, 25}) == "16-19,25");
}

void test_hybrid_coexistence_reservation() {
    auto hw = make_13900kf();
    auto res = kettle::HardwareProfile::compute_reserved_cpus(hw, true);
    KETTLE_CHECK(res.size() == 6);
    KETTLE_CHECK(res == std::vector<int>({14, 15, 28, 29, 30, 31}));
    hw.coexist.reserved_housekeeping_cpus = res;

    auto p = hw.physical_p_cores(true);
    auto e = hw.physical_e_cores(true);
    KETTLE_CHECK(p.size() == 7);
    KETTLE_CHECK(p == std::vector<int>({0, 2, 4, 6, 8, 10, 12}));
    KETTLE_CHECK(e.size() == 12);
}

void test_homogeneous_coexistence_reservation() {
    auto hw = make_10900();
    auto res = kettle::HardwareProfile::compute_reserved_cpus(hw, true);
    KETTLE_CHECK(res.size() == 2);
    KETTLE_CHECK(res[0] == 0 && res[1] == 10);
    hw.coexist.reserved_housekeeping_cpus = res;

    auto p = hw.physical_p_cores(true);
    KETTLE_CHECK(p.size() == 9);
}

void test_trueline_knee_selection() {
    std::vector<kettle::StreamPoint> pts = {
        {"1P", {0}, true, 0.0, 0.0, 16.0, 15.0, 40.0},
        {"2P", {0, 2}, true, 0.0, 0.0, 28.0, 26.0, 41.0},
        {"4P", {0, 2, 4, 6}, true, 0.0, 0.0, 37.5, 35.0, 43.0},
        {"6P", {0, 2, 4, 6, 8, 10}, true, 0.0, 0.0, 41.0, 39.0, 45.0},
        {"8P", {0, 2, 4, 6, 8, 10, 12, 14}, true, 0.0, 0.0, 42.0, 40.0, 47.0},
        {"8P+14E", {0, 2, 4, 6, 8, 10, 12, 14, 16, 17, 18, 19}, true, 0.0, 0.0, 42.2, 40.1, 50.0},
    };
    auto knee = kettle::select_optimal_decode_cpus(pts, 0.96);
    KETTLE_CHECK(knee == std::vector<int>({0, 2, 4, 6, 8, 10}));

    // Verify read_gbps takes precedence over triad_gbps and min_threads floor is respected.
    std::vector<kettle::StreamPoint> rpts = {
        {"1P", {0}, true, 30.0, 20.0, 15.0, 15.0, 40.0},
        {"4P", {0, 1, 2, 3}, true, 29.5, 25.0, 22.0, 21.0, 41.0},
        {"6P", {0, 1, 2, 3, 4, 5}, true, 29.8, 25.5, 22.5, 22.0, 42.0},
    };
    auto knee_min4 = kettle::select_optimal_decode_cpus(rpts, 0.96, 4);
    KETTLE_CHECK(knee_min4 == std::vector<int>({0, 1, 2, 3}));
}

void test_safe_max_rss_math() {
    KETTLE_CHECK(std::fabs(kettle::HardwareProfile::compute_safe_max_rss_gib(17.1, true) - 13.5) < 1e-6);
    KETTLE_CHECK(std::fabs(kettle::HardwareProfile::compute_safe_max_rss_gib(15.2, true) - 11.5) < 1e-6);
    KETTLE_CHECK(std::fabs(kettle::HardwareProfile::compute_safe_max_rss_gib(10.0, false) - 7.5) < 1e-6);
}

void test_toml_render_contains_all_sections() {
    auto hw = make_13900kf();
    hw.coexist.reserved_housekeeping_cpus = kettle::HardwareProfile::compute_reserved_cpus(hw, true);
    hw.coexist.recommended_max_rss_gib = kettle::HardwareProfile::compute_safe_max_rss_gib(hw.coexist.ram_available_gib, true);

    kettle::TrueLineReport tl;
    tl.peak_dram_gbps = 42.0;
    tl.optimal_decode_cpus = {0, 2, 4, 6, 8, 10};
    tl.optimal_prefill_cpus = hw.all_physical_cores(true);
    tl.barrier.recommended_barrier = "waitpkg-tpause";

    std::string toml = kettle::render_kettle_toml(hw, tl, "i9-13900kf-ddr4-3200", 82.0);
    for (const char* sec : {"[meta]", "[hardware]", "[trueline]", "[coexistence]", "[scheduler]",
                            "[kernels]", "[hybrid_ssm]", "[quant_policy]", "[server]"}) {
        KETTLE_CHECK(toml.find(sec) != std::string::npos);
    }
    KETTLE_CHECK(toml.find("tier = \"gfni-vnni\"") != std::string::npos);
}

} // namespace

int main() {
    test_cpu_mask_and_list_formatting();
    test_hybrid_coexistence_reservation();
    test_homogeneous_coexistence_reservation();
    test_trueline_knee_selection();
    test_safe_max_rss_math();
    test_toml_render_contains_all_sections();
    std::cout << "ALL 6 KETTLE-TUNE TESTS PASSED\n";
    return 0;
}
