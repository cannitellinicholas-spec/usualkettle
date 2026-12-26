// Zero-fork LD_PRELOAD producer for UsualKettle's SHM UMONITOR/UMWAIT GPU-launch-quiet gate.
// Usage on :18081: LD_PRELOAD=/path/to/libkettle_cuda_gate.so llama-server ...
#include "kettle/gpu_quiet_gate.hpp"

#include <dlfcn.h>
#include <fcntl.h>
#include <new>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace {

struct GateProducer {
    kettle::KettleGpuGateShm* shm = nullptr;
    uint64_t host_lease_tsc = 0;
    uint64_t launch_lease_tsc = 0;
    uint64_t drain_lease_tsc = 0;

    GateProducer() noexcept {
        const int fd = shm_open(kettle::kGpuGateShmName, O_CREAT | O_RDWR, 0666);
        if (fd < 0) return;
        if (ftruncate(fd, static_cast<off_t>(sizeof(kettle::KettleGpuGateShm))) != 0) {
            close(fd);
            return;
        }
        void* p = mmap(nullptr, sizeof(kettle::KettleGpuGateShm), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        close(fd);
        if (p == MAP_FAILED) return;
        shm = new (p) kettle::KettleGpuGateShm{};
        const uint64_t hz = kettle::detect_invariant_tsc_hz();
        shm->magic = kettle::kGpuGateMagic;
        shm->tsc_hz = hz;

        auto env_us = [&](const char* k, uint64_t def) -> uint64_t {
            const char* v = std::getenv(k);
            const uint64_t us = v ? static_cast<uint64_t>(std::atoll(v)) : def;
            return (us * hz) / 1'000'000ULL;
        };
        host_lease_tsc   = env_us("KETTLE_GPU_QUIET_HOST_US",   650);
        launch_lease_tsc = env_us("KETTLE_GPU_QUIET_LAUNCH_US", 120);
        drain_lease_tsc  = env_us("KETTLE_GPU_QUIET_DRAIN_US",   45);
    }

    inline void on_sync_enter() noexcept {
#if defined(__x86_64__)
        if (!shm) return;
        const uint64_t drain_end = __rdtsc() + drain_lease_tsc;
        const uint64_t cur = shm->quiet_deadline_tsc.load(std::memory_order_relaxed);
        if (cur == 0 || cur > drain_end) {
            shm->quiet_deadline_tsc.store(drain_end, std::memory_order_release);
        }
#endif
    }

    inline void on_sync_return() noexcept {
#if defined(__x86_64__)
        if (!shm) return;
        shm->quiet_deadline_tsc.store(__rdtsc() + host_lease_tsc, std::memory_order_release);
        shm->producer_epochs.fetch_add(1, std::memory_order_relaxed);
#endif
    }

    inline void on_gpu_submit() noexcept {
#if defined(__x86_64__)
        if (!shm) return;
        const uint64_t want = __rdtsc() + launch_lease_tsc;
        if (shm->quiet_deadline_tsc.load(std::memory_order_relaxed) < want) {
            shm->quiet_deadline_tsc.store(want, std::memory_order_release);
        }
#endif
    }
};

GateProducer& prod() noexcept {
    static GateProducer g;
    return g;
}

} // namespace

extern "C" {

using cuStreamSyncFn   = int (*)(void*);
using cudaStreamSyncFn = int (*)(void*);
using cuGraphLaunchFn  = int (*)(void*, void*);

int cuStreamSynchronize(void* hStream) {
    static auto real_fn = reinterpret_cast<cuStreamSyncFn>(dlsym(RTLD_NEXT, "cuStreamSynchronize"));
    if (!real_fn) return -1;
    prod().on_sync_enter();
    const int rc = real_fn(hStream);
    prod().on_sync_return();
    return rc;
}

int cudaStreamSynchronize(void* stream) {
    static auto real_fn = reinterpret_cast<cudaStreamSyncFn>(dlsym(RTLD_NEXT, "cudaStreamSynchronize"));
    if (!real_fn) return -1;
    prod().on_sync_enter();
    const int rc = real_fn(stream);
    prod().on_sync_return();
    return rc;
}

int cuGraphLaunch(void* hGraphExec, void* hStream) {
    static auto real_fn = reinterpret_cast<cuGraphLaunchFn>(dlsym(RTLD_NEXT, "cuGraphLaunch"));
    if (!real_fn) return -1;
    prod().on_gpu_submit();
    return real_fn(hGraphExec, hStream);
}

} // extern "C"
