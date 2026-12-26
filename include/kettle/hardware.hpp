#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace kettle {

struct IsaFlags {
    bool sse42 = false;
    bool avx = false;
    bool avx2 = false;
    bool fma = false;
    bool f16c = false;
    bool bmi1 = false;
    bool bmi2 = false;
    bool avx_vnni = false;
    bool gfni = false;
    bool waitpkg = false;
    bool clwb = false;
    bool movdir64b = false;
    bool sha_ni = false;
    bool avx512f = false;
    bool amx_tile = false;
    bool neon = false;

    std::string recommended_kernel_tier() const;
    std::vector<std::string> enabled_list() const;
};

enum class CoreKind {
    Unknown,
    Performance,
    Efficiency
};

struct LogicalCpu {
    int logical_id = 0;
    int physical_core_id = 0;
    int numa_node = 0;
    int max_freq_khz = 0;
    CoreKind kind = CoreKind::Unknown;
    bool is_primary_smt_sibling = true;
};

struct CacheSummary {
    size_t l1d_per_pcore_bytes = 0;
    size_t l1d_per_ecore_bytes = 0;
    size_t l2_per_pcore_bytes = 0;
    size_t l2_per_ecore_cluster_bytes = 0;
    size_t l3_total_bytes = 0;
    size_t total_on_die_sram_bytes = 0;
};

struct ThermalPowerInfo {
    double package_temp_c = -1.0;
    double max_core_temp_c = -1.0;
    uint64_t package_throttle_count = 0;
    double rapl_pl1_watts = -1.0;
    double rapl_pl2_watts = -1.0;
    std::string governor = "unknown";
    std::string thp_mode = "unknown";
};

struct CoexistenceInfo {
    double ram_total_gib = 0.0;
    double ram_available_gib = 0.0;
    double swap_used_gib = 0.0;
    bool gpu_server_detected = false;
    std::string detected_gpu_process;
    double recommended_max_rss_gib = 0.0;
    std::vector<int> reserved_housekeeping_cpus;
};

struct HardwareProfile {
    std::string hostname = "unknown";
    std::string os_name = "unknown";
    std::string arch = "unknown";
    std::string cpu_model = "unknown";
    bool is_hybrid = false;
    int physical_p_count = 0;
    int physical_e_count = 0;
    int logical_count = 0;

    IsaFlags isa;
    std::vector<LogicalCpu> cpus;
    CacheSummary cache;
    ThermalPowerInfo thermal;
    CoexistenceInfo coexist;

    std::vector<int> physical_p_cores(bool exclude_reserved = true) const;
    std::vector<int> physical_e_cores(bool exclude_reserved = true) const;
    std::vector<int> all_physical_cores(bool exclude_reserved = true) const;

    static std::string format_cpu_mask_hex(const std::vector<int>& cpus);
    static std::string format_cpu_list(const std::vector<int>& cpus);
    static std::vector<int> compute_reserved_cpus(const HardwareProfile& prof, bool coexist_enabled);
    static double compute_safe_max_rss_gib(double ram_avail_gib, bool gpu_detected);
};

HardwareProfile probe_hardware(bool coexist_enabled = true);
double read_current_package_temp_c();

} // namespace kettle
