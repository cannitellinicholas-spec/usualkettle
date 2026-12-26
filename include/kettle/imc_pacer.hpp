#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <ctime>

#if defined(__x86_64__) || defined(_M_X64)
#include <cpuid.h>
#include <immintrin.h>
#endif
#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif

namespace kettle {

inline uint64_t detect_invariant_tsc_hz() noexcept {
#if defined(__APPLE__) && (defined(__x86_64__) || defined(_M_X64))
    uint64_t hz = 0;
    size_t sz = sizeof(hz);
    if (sysctlbyname("machdep.tsc.frequency", &hz, &sz, nullptr, 0) == 0 && hz > 0) {
        return hz;
    }
#endif
#if defined(__x86_64__) || defined(_M_X64)
    unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (__get_cpuid_max(0, nullptr) >= 0x15) {
        __get_cpuid(0x15, &eax, &ebx, &ecx, &edx);
        if (eax != 0 && ebx != 0) {
            // Raptor Lake-S reports ecx = 38400000 Hz; Comet Lake often reports ecx = 0 (24 MHz crystal).
            const uint64_t crystal = (ecx != 0) ? static_cast<uint64_t>(ecx) : 24'000'000ULL;
            return (crystal * static_cast<uint64_t>(ebx)) / static_cast<uint64_t>(eax);
        }
    }
    timespec t0{}, t1{};
    clock_gettime(CLOCK_MONOTONIC, &t0);
    const uint64_t c0 = __rdtsc();
    timespec req{0, 2'000'000};
    nanosleep(&req, nullptr);
    const uint64_t c1 = __rdtsc();
    clock_gettime(CLOCK_MONOTONIC, &t1);
    const uint64_t ns = static_cast<uint64_t>(t1.tv_sec - t0.tv_sec) * 1'000'000'000ULL +
                        static_cast<uint64_t>(t1.tv_nsec - t0.tv_nsec);
    return ns ? (c1 - c0) * 1'000'000'000ULL / ns : 3'000'000'000ULL;
#else
    return 1'000'000'000ULL;
#endif
}

// Userspace IMC read-queue pacer: caps per-worker DRAM byte issue rate via invariant TSC
// and drains pending LFB/SQ entries with LFENCE + C0.1 _tpause(1, target).
class ImcBdpPacer {
public:
    void configure(int active_workers, double total_cap_gbps) noexcept {
        if (total_cap_gbps <= 0.0 || active_workers <= 0) {
            cycles_per_2kib_ = 0;
            max_burst_cycles_ = 0;
            return;
        }
        static const uint64_t tsc_hz = detect_invariant_tsc_hz();
        const double worker_bps = (total_cap_gbps * 1e9) / static_cast<double>(active_workers);
        cycles_per_2kib_ = static_cast<uint64_t>((2048.0 * static_cast<double>(tsc_hz)) / worker_bps);
        max_burst_cycles_ = cycles_per_2kib_ * 2; // Cap credit to <= 4 KiB burst.
    }

    bool enabled() const noexcept { return cycles_per_2kib_ != 0; }
    uint64_t cycles_per_2kib() const noexcept { return cycles_per_2kib_; }

    static ImcBdpPacer from_env(int active_workers) noexcept {
        ImcBdpPacer p;
        if (const char* s = std::getenv("KETTLE_IMC_MAX_GBPS")) {
            p.configure(active_workers, std::atof(s));
        }
        return p;
    }

#if defined(__x86_64__) || defined(_M_X64)
#if KETTLE_HAS_WAITPKG_INTRINSIC
    __attribute__((target("waitpkg")))
    static inline void wait_c01_tpause(uint64_t target_tsc) noexcept {
        while (__rdtsc() < target_tsc) {
            _tpause(1, target_tsc);
        }
    }
#endif
    static inline void wait_c01_until(uint64_t target_tsc, bool has_waitpkg) noexcept {
        _mm_lfence();
#if KETTLE_HAS_WAITPKG_INTRINSIC
        if (has_waitpkg) {
            wait_c01_tpause(target_tsc);
            return;
        }
#else
        (void)has_waitpkg;
#endif
        while (__rdtsc() < target_tsc) _mm_pause();
    }
#endif

    inline void pace_bytes(size_t bytes, uint64_t& worker_next_tsc, size_t& accum_bytes, bool has_waitpkg) const noexcept {
        if (cycles_per_2kib_ == 0) return;
        accum_bytes += bytes;
        if (accum_bytes < 2048) return;
#if defined(__x86_64__) || defined(_M_X64)
        const uint64_t quanta = accum_bytes >> 11;
        accum_bytes &= 2047;
        const uint64_t now = __rdtsc();
        if (worker_next_tsc == 0 || now > worker_next_tsc + max_burst_cycles_) {
            worker_next_tsc = now;
        }
        worker_next_tsc += quanta * cycles_per_2kib_;
        if (worker_next_tsc > now) {
            wait_c01_until(worker_next_tsc, has_waitpkg);
        }
#else
        (void)worker_next_tsc;
        (void)has_waitpkg;
        accum_bytes = 0;
#endif
    }

private:
    uint64_t cycles_per_2kib_ = 0;
    uint64_t max_burst_cycles_ = 0;
};

} // namespace kettle
