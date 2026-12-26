#include "kettle/hardware.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>

#include <unistd.h>

#if defined(__x86_64__) || defined(_M_X64)
#include <cpuid.h>
#endif

#if defined(__APPLE__)
#include <IOKit/IOKitLib.h>
#include <libproc.h>
#include <mach/mach.h>
#include <sys/sysctl.h>
#endif

namespace kettle {
namespace {

namespace fs = std::filesystem;

std::string trim(std::string s) {
    auto is_ws = [](unsigned char c) { return std::isspace(c) != 0; };
    while (!s.empty() && (s.front() == '\0' || is_ws(static_cast<unsigned char>(s.front())))) s.erase(s.begin());
    while (!s.empty() && (s.back() == '\0' || is_ws(static_cast<unsigned char>(s.back())))) s.pop_back();
    return s;
}

#if defined(__linux__)
std::string read_first_line(const fs::path& p) {
    std::ifstream in(p);
    if (!in) return "";
    std::string line;
    std::getline(in, line);
    return trim(line);
}

std::vector<int> parse_cpu_list_str(const std::string& raw) {
    std::vector<int> out;
    std::string s = trim(raw);
    if (s.empty()) return out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        tok = trim(tok);
        if (tok.empty()) continue;
        auto dash = tok.find('-');
        if (dash == std::string::npos) {
            out.push_back(std::stoi(tok));
        } else {
            int lo = std::stoi(tok.substr(0, dash));
            int hi = std::stoi(tok.substr(dash + 1));
            for (int i = lo; i <= hi; ++i) out.push_back(i);
        }
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

size_t parse_cache_size_bytes(const std::string& raw) {
    std::string s = trim(raw);
    if (s.empty()) return 0;
    size_t mult = 1;
    char back = static_cast<char>(std::toupper(static_cast<unsigned char>(s.back())));
    if (back == 'K') {
        mult = 1024;
        s.pop_back();
    } else if (back == 'M') {
        mult = 1024 * 1024;
        s.pop_back();
    } else if (back == 'G') {
        mult = 1024ULL * 1024ULL * 1024ULL;
        s.pop_back();
    }
    try {
        return std::stoull(s) * mult;
    } catch (...) {
        return 0;
    }
}

std::string read_thp_active_mode() {
    std::string s = read_first_line("/sys/kernel/mm/transparent_hugepage/enabled");
    auto l = s.find('[');
    auto r = s.find(']');
    if (l != std::string::npos && r != std::string::npos && r > l + 1) {
        return s.substr(l + 1, r - l - 1);
    }
    return s.empty() ? "unknown" : s;
}

void read_linux_mem_and_gpu(CoexistenceInfo& ci) {
    std::ifstream in("/proc/meminfo");
    double mem_total_kb = 0.0;
    double mem_avail_kb = 0.0;
    double swap_total_kb = 0.0;
    double swap_free_kb = 0.0;
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream iss(line);
        std::string key;
        double val = 0.0;
        if (!(iss >> key >> val)) continue;
        if (key == "MemTotal:") mem_total_kb = val;
        else if (key == "MemAvailable:") mem_avail_kb = val;
        else if (key == "SwapTotal:") swap_total_kb = val;
        else if (key == "SwapFree:") swap_free_kb = val;
    }
    constexpr double kKbPerGiB = 1024.0 * 1024.0;
    ci.ram_total_gib = mem_total_kb / kKbPerGiB;
    ci.ram_available_gib = mem_avail_kb / kKbPerGiB;
    ci.swap_used_gib = std::max(0.0, (swap_total_kb - swap_free_kb) / kKbPerGiB);

    const std::array<std::string, 4> gpu_procs = {"llama-server", "vllm", "ollama", "sglang"};
    std::error_code ec;
    for (const auto& entry : fs::directory_iterator("/proc", ec)) {
        if (!entry.is_directory(ec)) continue;
        std::string name = entry.path().filename().string();
        if (name.empty() || !std::all_of(name.begin(), name.end(), [](unsigned char c) { return std::isdigit(c) != 0; })) {
            continue;
        }
        std::string comm = read_first_line(entry.path() / "comm");
        std::string cmdline;
        std::ifstream cmd(entry.path() / "cmdline", std::ios::binary);
        if (cmd) {
            std::string raw((std::istreambuf_iterator<char>(cmd)), std::istreambuf_iterator<char>());
            std::replace(raw.begin(), raw.end(), '\0', ' ');
            cmdline = trim(raw);
        }
        for (const auto& gp : gpu_procs) {
            if (comm.find(gp) != std::string::npos || cmdline.find(gp) != std::string::npos) {
                if (cmdline.find("llama-server") != std::string::npos ||
                    comm.find("llama-server") != std::string::npos ||
                    comm.find("vllm") != std::string::npos ||
                    comm.find("ollama") != std::string::npos ||
                    comm.find("sglang") != std::string::npos) {
                    ci.gpu_server_detected = true;
                    ci.detected_gpu_process = comm.empty() ? gp : comm;
                    if (cmdline.find("-ngl") != std::string::npos || cmdline.find("--n-gpu-layers") != std::string::npos) {
                        ci.detected_gpu_process += " (GPU offload detected)";
                    }
                    return;
                }
            }
        }
    }
}

void read_linux_thermal_power(ThermalPowerInfo& tp) {
    tp.governor = read_first_line("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor");
    if (tp.governor.empty()) tp.governor = "unknown";
    tp.thp_mode = read_thp_active_mode();

    std::string pl1 = read_first_line("/sys/class/powercap/intel-rapl:0/constraint_0_power_limit_uw");
    std::string pl2 = read_first_line("/sys/class/powercap/intel-rapl:0/constraint_1_power_limit_uw");
    if (!pl1.empty()) {
        try { tp.rapl_pl1_watts = std::stod(pl1) / 1e6; } catch (...) {}
    }
    if (!pl2.empty()) {
        try { tp.rapl_pl2_watts = std::stod(pl2) / 1e6; } catch (...) {}
    }

    std::string thr = read_first_line("/sys/devices/system/cpu/cpu0/thermal_throttle/package_throttle_count");
    if (!thr.empty()) {
        try { tp.package_throttle_count = std::stoull(thr); } catch (...) {}
    }

    tp.package_temp_c = read_current_package_temp_c();

    double max_core = -1.0;
    std::error_code ec;
    if (fs::exists("/sys/class/hwmon", ec)) {
        for (const auto& entry : fs::directory_iterator("/sys/class/hwmon", ec)) {
            std::string hname = read_first_line(entry.path() / "name");
            if (hname != "coretemp" && hname != "k10temp" && hname != "zenpower") continue;
            for (const auto& f : fs::directory_iterator(entry.path(), ec)) {
                std::string fname = f.path().filename().string();
                if (fname.rfind("temp", 0) == 0 && fname.find("_input") != std::string::npos) {
                    std::string val = read_first_line(f.path());
                    if (!val.empty()) {
                        try {
                            double c = std::stod(val) / 1000.0;
                            if (c > max_core) max_core = c;
                        } catch (...) {}
                    }
                }
            }
        }
    }
    tp.max_core_temp_c = max_core;
}

void read_linux_topology_and_cache(HardwareProfile& hw) {
    std::set<int> p_set;
    std::set<int> e_set;

    auto core_list = parse_cpu_list_str(read_first_line("/sys/devices/cpu_core/cpus"));
    auto atom_list = parse_cpu_list_str(read_first_line("/sys/devices/cpu_atom/cpus"));
    for (int id : core_list) p_set.insert(id);
    for (int id : atom_list) e_set.insert(id);

    std::vector<int> online = parse_cpu_list_str(read_first_line("/sys/devices/system/cpu/online"));
    if (online.empty()) {
        long n = sysconf(_SC_NPROCESSORS_ONLN);
        for (int i = 0; i < n; ++i) online.push_back(i);
    }

    int max_freq_seen = 0;
    std::map<std::pair<int, int>, size_t> unique_l2_by_cache_id;
    std::map<int, size_t> unique_l3_by_id;

    for (int id : online) {
        fs::path base = fs::path("/sys/devices/system/cpu") / ("cpu" + std::to_string(id));
        LogicalCpu lc;
        lc.logical_id = id;

        std::string core_id_s = read_first_line(base / "topology/core_id");
        if (!core_id_s.empty()) {
            try { lc.physical_core_id = std::stoi(core_id_s); } catch (...) { lc.physical_core_id = id; }
        } else {
            lc.physical_core_id = id;
        }

        std::string sib_s = read_first_line(base / "topology/thread_siblings_list");
        auto sibs = parse_cpu_list_str(sib_s);
        lc.is_primary_smt_sibling = sibs.empty() || (id == sibs.front());

        std::string mf_s = read_first_line(base / "cpufreq/cpuinfo_max_freq");
        if (!mf_s.empty()) {
            try { lc.max_freq_khz = std::stoi(mf_s); } catch (...) {}
        }
        if (lc.max_freq_khz > max_freq_seen) max_freq_seen = lc.max_freq_khz;

        if (!p_set.empty() || !e_set.empty()) {
            if (p_set.count(id)) lc.kind = CoreKind::Performance;
            else if (e_set.count(id)) lc.kind = CoreKind::Efficiency;
            else lc.kind = CoreKind::Performance;
        } else {
            lc.kind = CoreKind::Performance;
        }

        // Cache summary
        std::error_code ec;
        for (int idx = 0; idx < 4; ++idx) {
            fs::path cdir = base / "cache" / ("index" + std::to_string(idx));
            if (!fs::exists(cdir, ec)) continue;
            std::string lvl = read_first_line(cdir / "level");
            std::string ctype = read_first_line(cdir / "type");
            size_t bytes = parse_cache_size_bytes(read_first_line(cdir / "size"));
            std::string shared_list = read_first_line(cdir / "shared_cpu_list");
            auto shared_cpus = parse_cpu_list_str(shared_list);
            int shared_rep = shared_cpus.empty() ? id : shared_cpus.front();

            if (lvl == "1" && ctype == "Data") {
                if (lc.kind == CoreKind::Efficiency) {
                    if (bytes > hw.cache.l1d_per_ecore_bytes) hw.cache.l1d_per_ecore_bytes = bytes;
                } else {
                    if (bytes > hw.cache.l1d_per_pcore_bytes) hw.cache.l1d_per_pcore_bytes = bytes;
                }
            } else if (lvl == "2") {
                unique_l2_by_cache_id[{2, shared_rep}] = bytes;
                if (lc.kind == CoreKind::Efficiency) {
                    if (bytes > hw.cache.l2_per_ecore_cluster_bytes) hw.cache.l2_per_ecore_cluster_bytes = bytes;
                } else {
                    if (bytes > hw.cache.l2_per_pcore_bytes) hw.cache.l2_per_pcore_bytes = bytes;
                }
            } else if (lvl == "3") {
                unique_l3_by_id[shared_rep] = bytes;
            }
        }

        hw.cpus.push_back(lc);
    }

    // Fallback hybrid detection if cpu_core/cpu_atom absent
    if (p_set.empty() && e_set.empty() && max_freq_seen > 0) {
        std::set<int> distinct_freqs;
        for (const auto& lc : hw.cpus) {
            if (lc.max_freq_khz > 0) distinct_freqs.insert(lc.max_freq_khz);
        }
        if (distinct_freqs.size() >= 2) {
            int threshold = static_cast<int>(max_freq_seen * 0.90);
            for (auto& lc : hw.cpus) {
                lc.kind = (lc.max_freq_khz >= threshold) ? CoreKind::Performance : CoreKind::Efficiency;
            }
        }
    }

    size_t total_l2 = 0;
    for (const auto& kv : unique_l2_by_cache_id) total_l2 += kv.second;
    size_t total_l3 = 0;
    for (const auto& kv : unique_l3_by_id) total_l3 += kv.second;
    hw.cache.l3_total_bytes = total_l3;
    hw.cache.total_on_die_sram_bytes = total_l2 + total_l3;

    hw.logical_count = static_cast<int>(hw.cpus.size());
    hw.physical_p_count = 0;
    hw.physical_e_count = 0;
    for (const auto& lc : hw.cpus) {
        if (!lc.is_primary_smt_sibling) continue;
        if (lc.kind == CoreKind::Efficiency) ++hw.physical_e_count;
        else ++hw.physical_p_count;
    }
    hw.is_hybrid = (hw.physical_p_count > 0 && hw.physical_e_count > 0);
}
#endif // __linux__

#if defined(__x86_64__) || defined(_M_X64)
void probe_x86_cpuid(HardwareProfile& hw) {
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;

    if (__get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
        hw.isa.sse42 = (ecx & (1u << 20)) != 0;
        hw.isa.avx = (ecx & (1u << 28)) != 0;
        hw.isa.fma = (ecx & (1u << 12)) != 0;
        hw.isa.f16c = (ecx & (1u << 29)) != 0;
    }

    if (__get_cpuid_max(0, nullptr) >= 7) {
        __get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx);
        hw.isa.bmi1 = (ebx & (1u << 3)) != 0;
        hw.isa.avx2 = (ebx & (1u << 5)) != 0;
        hw.isa.bmi2 = (ebx & (1u << 8)) != 0;
        hw.isa.avx512f = (ebx & (1u << 16)) != 0;
        hw.isa.clwb = (ebx & (1u << 24)) != 0;
        hw.isa.sha_ni = (ebx & (1u << 29)) != 0;
        hw.isa.waitpkg = (ecx & (1u << 5)) != 0;
        hw.isa.gfni = (ecx & (1u << 8)) != 0;
        hw.isa.movdir64b = (ecx & (1u << 28)) != 0;
        hw.isa.amx_tile = (edx & (1u << 24)) != 0;

        unsigned int max_subleaf = eax;
        if (max_subleaf >= 1) {
            __get_cpuid_count(7, 1, &eax, &ebx, &ecx, &edx);
            hw.isa.avx_vnni = (eax & (1u << 4)) != 0;
        }
    }

    unsigned int max_ext = __get_cpuid_max(0x80000000, nullptr);
    if (max_ext >= 0x80000004) {
        char brand[49]{};
        unsigned int* ptr = reinterpret_cast<unsigned int*>(brand);
        for (unsigned int i = 0; i < 3; ++i) {
            __get_cpuid(0x80000002 + i, &ptr[i * 4 + 0], &ptr[i * 4 + 1], &ptr[i * 4 + 2], &ptr[i * 4 + 3]);
        }
        hw.cpu_model = trim(std::string(brand, ::strnlen(brand, 48)));
    }
}
#endif

#if defined(__APPLE__)
template <typename T>
bool sysctl_get(const char* name, T& out) {
    size_t sz = sizeof(T);
    return sysctlbyname(name, &out, &sz, nullptr, 0) == 0;
}

std::string sysctl_str(const char* name) {
    size_t sz = 0;
    if (sysctlbyname(name, nullptr, &sz, nullptr, 0) != 0 || sz == 0) return "";
    std::string buf(sz, '\0');
    if (sysctlbyname(name, buf.data(), &sz, nullptr, 0) != 0) return "";
    while (!buf.empty() && buf.back() == '\0') buf.pop_back();
    return trim(buf);
}

void probe_apple(HardwareProfile& hw) {
    hw.os_name = "macos";
#if defined(__arm64__) || defined(__aarch64__)
    hw.arch = "arm64";
    hw.isa.neon = true;
#else
    hw.arch = "x86_64";
#endif
    std::string brand = sysctl_str("machdep.cpu.brand_string");
    if (!brand.empty()) hw.cpu_model = brand;

    int logical = 0;
    if (!sysctl_get("hw.logicalcpu", logical) || logical <= 0) logical = 1;
    int p_phys = 0;
    int e_phys = 0;
    bool has_p = sysctl_get("hw.perflevel0.physicalcpu", p_phys);
    bool has_e = sysctl_get("hw.perflevel1.physicalcpu", e_phys);

    if (has_p && has_e && p_phys > 0 && e_phys > 0) {
        hw.is_hybrid = true;
        hw.physical_p_count = p_phys;
        hw.physical_e_count = e_phys;
        int id = 0;
        for (int i = 0; i < p_phys; ++i, ++id) {
            hw.cpus.push_back({id, id, 0, 0, CoreKind::Performance, true});
        }
        for (int i = 0; i < e_phys; ++i, ++id) {
            hw.cpus.push_back({id, id, 0, 0, CoreKind::Efficiency, true});
        }
    } else {
        int phys = 0;
        if (!sysctl_get("hw.physicalcpu", phys) || phys <= 0) phys = logical;
        hw.is_hybrid = false;
        hw.physical_p_count = phys;
        hw.physical_e_count = 0;
        for (int i = 0; i < logical; ++i) {
            hw.cpus.push_back({i, i % phys, 0, 0, CoreKind::Performance, i < phys});
        }
    }
    hw.logical_count = static_cast<int>(hw.cpus.size());

    int64_t l1d = 0, l2 = 0, l3 = 0;
    if (sysctl_get("hw.l1dcachesize", l1d) && l1d > 0) hw.cache.l1d_per_pcore_bytes = static_cast<size_t>(l1d);
    if (sysctl_get("hw.l2cachesize", l2) && l2 > 0) hw.cache.l2_per_pcore_bytes = static_cast<size_t>(l2);
    if (sysctl_get("hw.l3cachesize", l3) && l3 > 0) hw.cache.l3_total_bytes = static_cast<size_t>(l3);

    size_t l2_instances = hw.is_hybrid ? 1u : static_cast<size_t>(std::max(1, hw.physical_p_count));
    std::array<uint64_t, 10> ccfg{};
    size_t ccfg_sz = sizeof(ccfg);
    if (sysctlbyname("hw.cacheconfig", ccfg.data(), &ccfg_sz, nullptr, 0) == 0 &&
        ccfg[0] > 0 && ccfg[2] > 0) {
        l2_instances = static_cast<size_t>(ccfg[0] / ccfg[2]);
    }
    hw.cache.total_on_die_sram_bytes =
        hw.cache.l2_per_pcore_bytes * l2_instances + hw.cache.l3_total_bytes;

    uint64_t mem_bytes = 0;
    if (sysctl_get("hw.memsize", mem_bytes)) {
        hw.coexist.ram_total_gib = static_cast<double>(mem_bytes) / (1024.0 * 1024.0 * 1024.0);
    }

    vm_statistics64_data_t vm{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    vm_size_t page_size = 0;
    host_page_size(mach_host_self(), &page_size);
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm), &count) == KERN_SUCCESS) {
        double avail_bytes = static_cast<double>(vm.free_count + vm.inactive_count + vm.speculative_count + vm.purgeable_count) *
                             static_cast<double>(page_size);
        hw.coexist.ram_available_gib = avail_bytes / (1024.0 * 1024.0 * 1024.0);
    } else {
        hw.coexist.ram_available_gib = hw.coexist.ram_total_gib * 0.5;
    }

    xsw_usage swap_u{};
    if (sysctl_get("vm.swapusage", swap_u)) {
        hw.coexist.swap_used_gib = static_cast<double>(swap_u.xsu_used) / (1024.0 * 1024.0 * 1024.0);
    }

    // Detect live GPU servers on macOS (e.g. llama-vulkan / llama-vk / gpu-server / ollama).
    int n_pids = proc_listallpids(nullptr, 0);
    if (n_pids > 0) {
        std::vector<pid_t> pids(static_cast<size_t>(n_pids) * 2);
        n_pids = proc_listallpids(pids.data(), static_cast<int>(pids.size() * sizeof(pid_t)));
        char pathbuf[PROC_PIDPATHINFO_MAXSIZE]{};
        for (int i = 0; i < n_pids; ++i) {
            if (pids[i] <= 0) continue;
            if (proc_pidpath(pids[i], pathbuf, sizeof(pathbuf)) > 0) {
                std::string p(pathbuf);
                std::string lower = p;
                std::transform(lower.begin(), lower.end(), lower.begin(),
                               [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                if (lower.find("gpu-server") != std::string::npos ||
                    lower.find("llama-server") != std::string::npos ||
                    lower.find("llama-vulkan") != std::string::npos ||
                    lower.find("llama-vk") != std::string::npos ||
                    lower.find("ollama") != std::string::npos) {
                    hw.coexist.gpu_server_detected = true;
                    auto slash = p.find_last_of('/');
                    hw.coexist.detected_gpu_process = (slash == std::string::npos) ? p : p.substr(slash + 1);
                    break;
                }
            }
        }
    }

    hw.thermal.governor = "macos-managed";
    hw.thermal.thp_mode = "superpage-2m";
    hw.thermal.package_temp_c = read_current_package_temp_c();
    hw.thermal.max_core_temp_c = hw.thermal.package_temp_c;
}
#endif

} // namespace

std::string IsaFlags::recommended_kernel_tier() const {
    if (gfni && avx_vnni) return "gfni-vnni";
    if (avx_vnni) return "avx-vnni";
    if (avx2 && fma) return "avx2-fma";
    if (neon) return "neon";
    return "scalar";
}

std::vector<std::string> IsaFlags::enabled_list() const {
    std::vector<std::string> out;
    if (sse42) out.push_back("sse4.2");
    if (avx) out.push_back("avx");
    if (avx2) out.push_back("avx2");
    if (fma) out.push_back("fma");
    if (f16c) out.push_back("f16c");
    if (bmi1) out.push_back("bmi1");
    if (bmi2) out.push_back("bmi2");
    if (avx_vnni) out.push_back("avx_vnni");
    if (gfni) out.push_back("gfni");
    if (waitpkg) out.push_back("waitpkg");
    if (clwb) out.push_back("clwb");
    if (movdir64b) out.push_back("movdir64b");
    if (sha_ni) out.push_back("sha_ni");
    if (avx512f) out.push_back("avx512f");
    if (amx_tile) out.push_back("amx_tile");
    if (neon) out.push_back("neon");
    return out;
}

std::vector<int> HardwareProfile::physical_p_cores(bool exclude_reserved) const {
    std::set<int> res(coexist.reserved_housekeeping_cpus.begin(), coexist.reserved_housekeeping_cpus.end());
    std::vector<int> out;
    for (const auto& lc : cpus) {
        if (!lc.is_primary_smt_sibling) continue;
        if (lc.kind == CoreKind::Efficiency) continue;
        if (exclude_reserved && res.count(lc.logical_id)) continue;
        out.push_back(lc.logical_id);
    }
    std::sort(out.begin(), out.end());
    return out;
}

std::vector<int> HardwareProfile::physical_e_cores(bool exclude_reserved) const {
    std::set<int> res(coexist.reserved_housekeeping_cpus.begin(), coexist.reserved_housekeeping_cpus.end());
    std::vector<int> out;
    for (const auto& lc : cpus) {
        if (!lc.is_primary_smt_sibling) continue;
        if (lc.kind != CoreKind::Efficiency) continue;
        if (exclude_reserved && res.count(lc.logical_id)) continue;
        out.push_back(lc.logical_id);
    }
    std::sort(out.begin(), out.end());
    return out;
}

std::vector<int> HardwareProfile::all_physical_cores(bool exclude_reserved) const {
    auto p = physical_p_cores(exclude_reserved);
    auto e = physical_e_cores(exclude_reserved);
    p.insert(p.end(), e.begin(), e.end());
    std::sort(p.begin(), p.end());
    return p;
}

std::string HardwareProfile::format_cpu_mask_hex(const std::vector<int>& cpus) {
    if (cpus.empty()) return "0x0";
    int max_id = *std::max_element(cpus.begin(), cpus.end());
    size_t n_words = static_cast<size_t>(max_id / 64) + 1;
    std::vector<uint64_t> words(n_words, 0);
    for (int id : cpus) {
        if (id >= 0) words[static_cast<size_t>(id / 64)] |= (uint64_t{1} << (id % 64));
    }
    std::ostringstream oss;
    oss << "0x";
    bool started = false;
    for (size_t i = n_words; i-- > 0;) {
        if (!started && words[i] == 0 && i > 0) continue;
        if (!started) {
            oss << std::hex << words[i];
            started = true;
        } else {
            oss.width(16);
            oss.fill('0');
            oss << std::hex << words[i];
        }
    }
    return oss.str();
}

std::string HardwareProfile::format_cpu_list(const std::vector<int>& cpus) {
    if (cpus.empty()) return "";
    std::vector<int> sorted = cpus;
    std::sort(sorted.begin(), sorted.end());
    sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());

    std::ostringstream oss;
    size_t i = 0;
    while (i < sorted.size()) {
        size_t j = i;
        while (j + 1 < sorted.size() && sorted[j + 1] == sorted[j] + 1) ++j;
        if (i > 0) oss << ",";
        if (j > i + 1) {
            oss << sorted[i] << "-" << sorted[j];
        } else if (j == i + 1) {
            oss << sorted[i] << "," << sorted[j];
        } else {
            oss << sorted[i];
        }
        i = j + 1;
    }
    return oss.str();
}

std::vector<int> HardwareProfile::compute_reserved_cpus(const HardwareProfile& prof, bool coexist_enabled) {
    std::vector<int> res;
    if (!coexist_enabled) return res;

    if (prof.is_hybrid) {
        std::vector<int> e_ids;
        std::vector<int> p_phys_ids;
        for (const auto& lc : prof.cpus) {
            if (lc.kind == CoreKind::Efficiency && lc.is_primary_smt_sibling) {
                e_ids.push_back(lc.logical_id);
            } else if (lc.kind == CoreKind::Performance && lc.is_primary_smt_sibling) {
                p_phys_ids.push_back(lc.physical_core_id);
            }
        }
        std::sort(e_ids.begin(), e_ids.end());
        std::sort(p_phys_ids.begin(), p_phys_ids.end());
        p_phys_ids.erase(std::unique(p_phys_ids.begin(), p_phys_ids.end()), p_phys_ids.end());

        // Reserve the last full 4-core E-cluster (so OS/IRQs don't share L2 with sidecar E-cores).
        if (e_ids.size() >= 8) {
            for (size_t i = e_ids.size() - 4; i < e_ids.size(); ++i) res.push_back(e_ids[i]);
        } else if (e_ids.size() >= 4) {
            res.push_back(e_ids[e_ids.size() - 2]);
            res.push_back(e_ids[e_ids.size() - 1]);
        }

        // On >=8 P-core hybrid CPUs, reserve the last P-core (+ all SMT siblings)
        // as a dedicated low-jitter GPU host / CUDA submission core.
        if (prof.physical_p_count >= 8 && !p_phys_ids.empty()) {
            const int last_p_phys = p_phys_ids.back();
            for (const auto& lc : prof.cpus) {
                if (lc.kind == CoreKind::Performance && lc.physical_core_id == last_p_phys) {
                    res.push_back(lc.logical_id);
                }
            }
        }

        if (!res.empty()) {
            std::sort(res.begin(), res.end());
            res.erase(std::unique(res.begin(), res.end()), res.end());
            return res;
        }
    }

    int phys_count = prof.physical_p_count + prof.physical_e_count;
    if (phys_count >= 4 && !prof.cpus.empty()) {
        int target_phys = -1;
        for (const auto& lc : prof.cpus) {
            if (lc.is_primary_smt_sibling) {
                target_phys = lc.physical_core_id;
                break;
            }
        }
        if (target_phys >= 0) {
            for (const auto& lc : prof.cpus) {
                if (lc.physical_core_id == target_phys) res.push_back(lc.logical_id);
            }
            std::sort(res.begin(), res.end());
        }
    }
    return res;
}

double HardwareProfile::compute_safe_max_rss_gib(double ram_avail_gib, bool gpu_detected) {
    double headroom = gpu_detected ? 3.5 : 2.5;
    double raw = ram_avail_gib - headroom;
    if (raw <= 0.0) return 0.0;
    return std::floor(raw * 2.0) / 2.0;
}

#if defined(__APPLE__)
namespace apple_smc {
struct SmcKeyData {
    struct Vers { uint8_t major, minor, build, reserved[1]; uint16_t release; };
    struct PLimit { uint16_t version, length; uint32_t cpu, gpu, mem; };
    struct KeyInfo { uint32_t dataSize; uint32_t dataType; uint8_t dataAttributes; };
    uint32_t key = 0;
    Vers vers{};
    PLimit pLimitData{};
    KeyInfo keyInfo{};
    uint8_t result = 0, status = 0, data8 = 0, pad0 = 0;
    uint32_t data32 = 0;
    uint8_t bytes[32]{};
};

constexpr uint32_t fourcc(const char s[5]) {
    return (static_cast<uint32_t>(static_cast<uint8_t>(s[0])) << 24) |
           (static_cast<uint32_t>(static_cast<uint8_t>(s[1])) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(s[2])) << 8)  |
            static_cast<uint32_t>(static_cast<uint8_t>(s[3]));
}

inline double read_key_c(io_connect_t conn, const char key_str[5]) {
    SmcKeyData in{}, out{};
    size_t out_sz = sizeof(out);
    in.key = fourcc(key_str);
    in.data8 = 9; // SMC_CMD_READ_KEYINFO
    if (IOConnectCallStructMethod(conn, 2, &in, sizeof(in), &out, &out_sz) != KERN_SUCCESS ||
        out.keyInfo.dataSize == 0) {
        return -1.0;
    }
    const uint32_t dtype = out.keyInfo.dataType;
    const uint32_t dsize = out.keyInfo.dataSize;
    in.keyInfo.dataSize = dsize;
    in.data8 = 5; // SMC_CMD_READ_BYTES
    out = {};
    out_sz = sizeof(out);
    if (IOConnectCallStructMethod(conn, 2, &in, sizeof(in), &out, &out_sz) != KERN_SUCCESS) {
        return -1.0;
    }
    if (dtype == fourcc("sp78") && dsize == 2) {
        int16_t raw = static_cast<int16_t>((static_cast<uint16_t>(out.bytes[0]) << 8) | out.bytes[1]);
        return static_cast<double>(raw) / 256.0;
    }
    if (dtype == fourcc("flt ") && dsize == 4) {
        float f = 0.0f;
        std::memcpy(&f, out.bytes, 4);
        return static_cast<double>(f);
    }
    return -1.0;
}

inline double read_cpu_temp_c() {
    io_service_t svc = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("AppleSMC"));
    if (!svc) return -1.0;
    io_connect_t conn = 0;
    kern_return_t kr = IOServiceOpen(svc, mach_task_self(), 0, &conn);
    IOObjectRelease(svc);
    if (kr != KERN_SUCCESS) return -1.0;
    double best = -1.0;
    for (const char* k : {"TCXc", "TCXC", "TC0c", "TC0D", "TC0P"}) {
        double c = read_key_c(conn, k);
        if (c > 10.0 && c < 130.0) {
            best = c;
            break;
        }
    }
    IOServiceClose(conn);
    return best;
}
} // namespace apple_smc
#endif

double read_current_package_temp_c() {
#if defined(__APPLE__)
    return apple_smc::read_cpu_temp_c();
#elif defined(__linux__)
    std::error_code ec;
    double pkg_temp = -1.0;
    if (fs::exists("/sys/class/hwmon", ec)) {
        for (const auto& entry : fs::directory_iterator("/sys/class/hwmon", ec)) {
            std::string hname = read_first_line(entry.path() / "name");
            if (hname != "coretemp" && hname != "k10temp" && hname != "zenpower") continue;
            for (int i = 1; i <= 16; ++i) {
                std::string label = read_first_line(entry.path() / ("temp" + std::to_string(i) + "_label"));
                std::string input = read_first_line(entry.path() / ("temp" + std::to_string(i) + "_input"));
                if (input.empty()) continue;
                if (label.find("Package") != std::string::npos || label.find("Tctl") != std::string::npos ||
                    label.find("Tdie") != std::string::npos || (i == 1 && pkg_temp < 0.0)) {
                    try {
                        double c = std::stod(input) / 1000.0;
                        if (label.find("Package") != std::string::npos || label.find("Tctl") != std::string::npos) {
                            return c;
                        }
                        if (c > pkg_temp) pkg_temp = c;
                    } catch (...) {}
                }
            }
        }
    }
    if (pkg_temp >= 0.0) return pkg_temp;
    if (fs::exists("/sys/class/thermal", ec)) {
        for (const auto& entry : fs::directory_iterator("/sys/class/thermal", ec)) {
            std::string ttype = read_first_line(entry.path() / "type");
            if (ttype == "x86_pkg_temp") {
                std::string val = read_first_line(entry.path() / "temp");
                if (!val.empty()) {
                    try { return std::stod(val) / 1000.0; } catch (...) {}
                }
            }
        }
    }
#endif
    return -1.0;
}

HardwareProfile probe_hardware(bool coexist_enabled) {
    HardwareProfile hw;

    char hostbuf[256]{};
    if (gethostname(hostbuf, sizeof(hostbuf) - 1) == 0) {
        hw.hostname = hostbuf;
    }

#if defined(__linux__)
    hw.os_name = "linux";
#if defined(__x86_64__)
    hw.arch = "x86_64";
    probe_x86_cpuid(hw);
#elif defined(__aarch64__)
    hw.arch = "arm64";
    hw.isa.neon = true;
#endif
    read_linux_topology_and_cache(hw);
    read_linux_thermal_power(hw.thermal);
    read_linux_mem_and_gpu(hw.coexist);
#elif defined(__APPLE__)
    probe_apple(hw);
#if defined(__x86_64__)
    probe_x86_cpuid(hw);
#endif
#endif

    hw.coexist.reserved_housekeeping_cpus = HardwareProfile::compute_reserved_cpus(hw, coexist_enabled);
    hw.coexist.recommended_max_rss_gib = HardwareProfile::compute_safe_max_rss_gib(
        hw.coexist.ram_available_gib, hw.coexist.gpu_server_detected);

    return hw;
}

} // namespace kettle
