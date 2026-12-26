#pragma once

#include "kettle/imc_pacer.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <fstream>

#if defined(__linux__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace kettle {

inline constexpr uint64_t kGpuGateMagic = 0x4B4554544C474154ULL; // "KETTLGAT"
inline constexpr const char* kGpuGateShmName = "/kettle_gpu_gate_v1";

struct alignas(64) KettleGpuGateShm {
    uint64_t magic;
    uint64_t tsc_hz;
    uint8_t  pad0[48];

    // Isolated monitored cache line written ONLY by GPU producer on sync-exit/launch/sync-enter.
    alignas(64) std::atomic<uint64_t> quiet_deadline_tsc{0};
    uint8_t  pad1[56];

    // Separate telemetry cache lines (never trigger false UMONITOR wakeups).
    alignas(64) std::atomic<uint64_t> producer_epochs{0};
    alignas(64) std::atomic<uint64_t> consumer_pauses{0};
    std::atomic<uint64_t> consumer_paused_tsc{0};
};
static_assert(sizeof(KettleGpuGateShm) == 256, "KettleGpuGateShm must be 256 bytes");

class GpuQuietGateConsumer {
public:
    bool init_readonly() noexcept {
#if (defined(__linux__) || defined(__APPLE__)) && defined(__x86_64__)
        if (std::getenv("KETTLE_NO_GPU_GATE") != nullptr) return false;
        const int fd = shm_open(kGpuGateShmName, O_RDWR, 0666);
        if (fd < 0) return false;
        struct stat st{};
        if (fstat(fd, &st) != 0 || static_cast<size_t>(st.st_size) < sizeof(KettleGpuGateShm)) {
            close(fd);
            return false;
        }
        void* p = mmap(nullptr, sizeof(KettleGpuGateShm), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        close(fd);
        if (p == MAP_FAILED) return false;
        shm_ = static_cast<KettleGpuGateShm*>(p);
        owns_map_ = true;

        tsc_hz_ = detect_invariant_tsc_hz();
        failsafe_max_tsc_ = (tsc_hz_ * 1800ULL) / 1'000'000ULL; // Hard 1.8 ms fail-safe cap.

#if defined(__linux__)
        uint64_t kernel_max = 100'000;
        std::ifstream in("/sys/devices/system/cpu/umwait_control/max_time");
        if (in) in >> kernel_max;
        step_tsc_ = std::clamp<uint64_t>((kernel_max * 4) / 5, 10'000, 90'000);

        unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
        if (__get_cpuid_max(0, nullptr) >= 7) {
            __get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx);
            has_waitpkg_ = (ecx & (1u << 5)) != 0;
        }
#else
        step_tsc_ = 80'000ULL;
        has_waitpkg_ = false;
#endif
        return true;
#else
        return false;
#endif
    }

    // Attach to an in-process SHM struct (for unit tests).
    void attach_local(KettleGpuGateShm* shm) noexcept {
        shm_ = shm;
        owns_map_ = false;
        tsc_hz_ = detect_invariant_tsc_hz();
        failsafe_max_tsc_ = (tsc_hz_ * 1800ULL) / 1'000'000ULL;
        step_tsc_ = 80'000ULL;
        has_waitpkg_ = false;
    }

    ~GpuQuietGateConsumer() {
#if defined(__linux__) || defined(__APPLE__)
        if (owns_map_ && shm_) {
            munmap(shm_, sizeof(KettleGpuGateShm));
        }
#endif
    }

    bool active() const noexcept { return shm_ != nullptr; }

#if defined(__x86_64__) && KETTLE_HAS_WAITPKG_INTRINSIC
    __attribute__((target("waitpkg")))
    void umwait_loop(uint64_t hard_cap_tsc) noexcept {
        _mm_lfence();
        const uint64_t t0 = __rdtsc();
        while (true) {
            uint64_t now = __rdtsc();
            if (now >= hard_cap_tsc) break;
            uint64_t dl = shm_->quiet_deadline_tsc.load(std::memory_order_acquire);
            if (now >= dl) break;

            _umonitor(const_cast<void*>(static_cast<const volatile void*>(&shm_->quiet_deadline_tsc)));
            dl = shm_->quiet_deadline_tsc.load(std::memory_order_acquire);
            now = __rdtsc();
            if (now >= dl || now >= hard_cap_tsc) break;

            const uint64_t target = std::min({dl, hard_cap_tsc, now + step_tsc_});
            _umwait(1, target); // C0.1 fast wake (~15-25 ns on coherency snoop).
        }
        shm_->consumer_pauses.fetch_add(1, std::memory_order_relaxed);
        shm_->consumer_paused_tsc.fetch_add(__rdtsc() - t0, std::memory_order_relaxed);
    }
#endif

    inline void poll_and_wait() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
        if (!shm_) [[likely]] return;
        const uint64_t dl = shm_->quiet_deadline_tsc.load(std::memory_order_acquire);
        if (dl == 0) [[likely]] return;
        const uint64_t now = __rdtsc();
        if (now >= dl) [[likely]] return;
        const uint64_t cap = now + failsafe_max_tsc_;
#if KETTLE_HAS_WAITPKG_INTRINSIC
        if (has_waitpkg_) {
            umwait_loop(cap);
            return;
        }
#endif
        _mm_lfence();
        const uint64_t t0 = __rdtsc();
        while (true) {
            const uint64_t cur = __rdtsc();
            const uint64_t cur_dl = shm_->quiet_deadline_tsc.load(std::memory_order_acquire);
            if (cur >= cur_dl || cur >= cap) break;
            _mm_pause();
            _mm_pause();
            _mm_pause();
            _mm_pause();
        }
        shm_->consumer_pauses.fetch_add(1, std::memory_order_relaxed);
        shm_->consumer_paused_tsc.fetch_add(__rdtsc() - t0, std::memory_order_relaxed);
#endif
    }

private:
    KettleGpuGateShm* shm_ = nullptr;
    bool owns_map_ = false;
    uint64_t tsc_hz_ = 3'000'000'000ULL;
    uint64_t failsafe_max_tsc_ = 5'400'000ULL;
    uint64_t step_tsc_ = 80'000ULL;
    bool has_waitpkg_ = false;
};

} // namespace kettle
