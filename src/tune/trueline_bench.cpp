#include "kettle/trueline.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <sstream>
#include <thread>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace kettle {
namespace {

using Clock = std::chrono::steady_clock;

void pin_current_thread(int cpu_id) {
#if defined(__linux__)
    if (cpu_id < 0) return;
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(cpu_id, &cpuset);
    pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
#else
    (void)cpu_id;
#endif
}

inline void cpu_relax() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#elif defined(__aarch64__) || defined(__arm64__)
    asm volatile("yield" ::: "memory");
#endif
}

#if defined(__x86_64__) && KETTLE_HAS_WAITPKG_INTRINSIC
__attribute__((target("waitpkg")))
inline void waitpkg_pause_short() {
    unsigned long long tsc = __rdtsc();
    // C0.1 low-power wake-on-event (~1200 TSC cycles max window) avoids C0.2 blind-sleep thrash.
    _tpause(1, tsc + 1200);
}
#endif

struct AlignedBuffer {
    double* ptr = nullptr;
    size_t bytes = 0;
    bool mmap_backed = false;

    AlignedBuffer() = default;
    ~AlignedBuffer() { release(); }
    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;

    void release() {
        if (!ptr) return;
#if defined(__linux__)
        if (mmap_backed) {
            munmap(ptr, bytes);
            ptr = nullptr;
            bytes = 0;
            mmap_backed = false;
            return;
        }
#endif
        std::free(ptr);
        ptr = nullptr;
        bytes = 0;
    }

    bool alloc(size_t n_bytes, bool use_hugepages) {
        release();
        bytes = n_bytes;
#if defined(__linux__)
        void* p = mmap(nullptr, n_bytes, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p != MAP_FAILED) {
            madvise(p, n_bytes, use_hugepages ? MADV_HUGEPAGE : MADV_NOHUGEPAGE);
            ptr = static_cast<double*>(p);
            mmap_backed = true;
            return true;
        }
#else
        (void)use_hugepages;
#endif
        size_t align = 64;
        size_t rounded = ((n_bytes + align - 1) / align) * align;
        void* p2 = std::aligned_alloc(align, rounded);
        if (!p2) return false;
        ptr = static_cast<double*>(p2);
        mmap_backed = false;
        return true;
    }
};

class SenseBarrier {
public:
    explicit SenseBarrier(int parties) : parties_(parties) {}

    void wait_cv() {
        std::unique_lock<std::mutex> lock(mu_);
        int gen = generation_.load(std::memory_order_relaxed);
        if (--cv_count_ == 0) {
            cv_count_ = parties_;
            generation_.store(gen + 1, std::memory_order_relaxed);
            cv_.notify_all();
        } else {
            cv_.wait(lock, [this, gen] { return generation_.load(std::memory_order_relaxed) != gen; });
        }
    }

    void wait_spin_with_sense(bool& thread_sense) {
        thread_sense = !thread_sense;
        if (count_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            count_.store(parties_, std::memory_order_relaxed);
            sense_.store(thread_sense, std::memory_order_release);
        } else {
            while (sense_.load(std::memory_order_acquire) != thread_sense) {
                cpu_relax();
            }
        }
    }

#if defined(__x86_64__) && KETTLE_HAS_WAITPKG_INTRINSIC
    void wait_tpause_with_sense(bool& thread_sense) {
        thread_sense = !thread_sense;
        if (count_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            count_.store(parties_, std::memory_order_relaxed);
            sense_.store(thread_sense, std::memory_order_release);
        } else {
            while (sense_.load(std::memory_order_acquire) != thread_sense) {
                waitpkg_pause_short();
            }
        }
    }
#endif

private:
    int parties_;
    alignas(64) std::atomic<int> count_{parties_};
    alignas(64) std::atomic<bool> sense_{false};
    alignas(64) std::atomic<int> generation_{0};
    std::mutex mu_;
    std::condition_variable cv_;
    int cv_count_{parties_};
};

#if defined(__x86_64__) || defined(_M_X64)
__attribute__((target("avx2")))
double stream_pure_read_avx2(const double* a, size_t lo, size_t hi) {
    __m256d s0 = _mm256_setzero_pd();
    __m256d s1 = _mm256_setzero_pd();
    __m256d s2 = _mm256_setzero_pd();
    __m256d s3 = _mm256_setzero_pd();
    size_t i = lo;
    for (; i + 16 <= hi; i += 16) {
        s0 = _mm256_add_pd(s0, _mm256_loadu_pd(a + i));
        s1 = _mm256_add_pd(s1, _mm256_loadu_pd(a + i + 4));
        s2 = _mm256_add_pd(s2, _mm256_loadu_pd(a + i + 8));
        s3 = _mm256_add_pd(s3, _mm256_loadu_pd(a + i + 12));
    }
    s0 = _mm256_add_pd(_mm256_add_pd(s0, s1), _mm256_add_pd(s2, s3));
    alignas(32) double tmp[4];
    _mm256_store_pd(tmp, s0);
    double sum = tmp[0] + tmp[1] + tmp[2] + tmp[3];
    for (; i < hi; ++i) sum += a[i];
    return sum;
}

__attribute__((target("avx2,fma")))
void stream_triad_nt_avx2(double* a, const double* b, const double* c, double scalar, size_t lo, size_t hi) {
    const __m256d vs = _mm256_set1_pd(scalar);
    size_t i = lo;
    while (i < hi && (reinterpret_cast<uintptr_t>(a + i) & 31u) != 0) {
        a[i] = b[i] + scalar * c[i];
        ++i;
    }
    for (; i + 16 <= hi; i += 16) {
        _mm256_stream_pd(a + i,      _mm256_fmadd_pd(vs, _mm256_loadu_pd(c + i),      _mm256_loadu_pd(b + i)));
        _mm256_stream_pd(a + i + 4,  _mm256_fmadd_pd(vs, _mm256_loadu_pd(c + i + 4),  _mm256_loadu_pd(b + i + 4)));
        _mm256_stream_pd(a + i + 8,  _mm256_fmadd_pd(vs, _mm256_loadu_pd(c + i + 8),  _mm256_loadu_pd(b + i + 8)));
        _mm256_stream_pd(a + i + 12, _mm256_fmadd_pd(vs, _mm256_loadu_pd(c + i + 12), _mm256_loadu_pd(b + i + 12)));
    }
    for (; i + 4 <= hi; i += 4) {
        _mm256_stream_pd(a + i, _mm256_fmadd_pd(vs, _mm256_loadu_pd(c + i), _mm256_loadu_pd(b + i)));
    }
    for (; i < hi; ++i) {
        a[i] = b[i] + scalar * c[i];
    }
    _mm_sfence();
}

__attribute__((target("avx2,fma")))
double bench_packed_fma_avx2_gflops(int outer_iters) {
    volatile float sink = 0.0f;
    __m256 a0 = _mm256_set1_ps(1.01f), a1 = _mm256_set1_ps(1.02f);
    __m256 a2 = _mm256_set1_ps(1.03f), a3 = _mm256_set1_ps(1.04f);
    __m256 a4 = _mm256_set1_ps(1.05f), a5 = _mm256_set1_ps(1.06f);
    __m256 a6 = _mm256_set1_ps(1.07f), a7 = _mm256_set1_ps(1.08f);
    const __m256 m = _mm256_set1_ps(1.00001f);
    const __m256 b = _mm256_set1_ps(0.00001f);

    auto t0 = Clock::now();
    constexpr int inner = 4096;
    for (int o = 0; o < outer_iters; ++o) {
        for (int i = 0; i < inner; ++i) {
            a0 = _mm256_fmadd_ps(a0, m, b);
            a1 = _mm256_fmadd_ps(a1, m, b);
            a2 = _mm256_fmadd_ps(a2, m, b);
            a3 = _mm256_fmadd_ps(a3, m, b);
            a4 = _mm256_fmadd_ps(a4, m, b);
            a5 = _mm256_fmadd_ps(a5, m, b);
            a6 = _mm256_fmadd_ps(a6, m, b);
            a7 = _mm256_fmadd_ps(a7, m, b);
        }
    }
    double sec = std::chrono::duration<double>(Clock::now() - t0).count();
    __m256 s = _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)),
                             _mm256_add_ps(_mm256_add_ps(a4, a5), _mm256_add_ps(a6, a7)));
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, s);
    sink = tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
    (void)sink;
    // 8 YMM x 8 lanes x 2 FLOPs (FMA) = 128 FLOPs/iter
    double flops = static_cast<double>(outer_iters) * inner * 128.0;
    return (sec > 0.0) ? (flops / sec / 1e9) : 0.0;
}
#endif

double stream_pure_read_scalar(const double* a, size_t lo, size_t hi) {
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    size_t i = lo;
    for (; i + 4 <= hi; i += 4) {
        s0 += a[i];
        s1 += a[i + 1];
        s2 += a[i + 2];
        s3 += a[i + 3];
    }
    double sum = (s0 + s1) + (s2 + s3);
    for (; i < hi; ++i) sum += a[i];
    return sum;
}

StreamPoint bench_stream_point(const std::string& label,
                               const std::vector<int>& cpu_ids,
                               bool use_hugepages,
                               bool use_avx2_fma,
                               size_t array_bytes,
                               int iterations) {
    StreamPoint pt;
    pt.label = label;
    pt.cpu_ids = cpu_ids;
    pt.use_hugepages = use_hugepages;

    const size_t n = array_bytes / sizeof(double);
    const int n_threads = static_cast<int>(cpu_ids.size());
    if (n == 0 || n_threads <= 0) return pt;

    AlignedBuffer a, b, c;
    if (!a.alloc(n * sizeof(double), use_hugepages) ||
        !b.alloc(n * sizeof(double), use_hugepages) ||
        !c.alloc(n * sizeof(double), use_hugepages)) {
        return pt;
    }

    constexpr double scalar = 3.0;
    SenseBarrier barrier(n_threads);
    std::atomic<double> best_read_s{1e9};
    std::atomic<double> best_copy_s{1e9};
    std::atomic<double> best_triad_s{1e9};
    std::atomic<double> best_triad_nt_s{1e9};
    std::atomic<double> sink_total{0.0};

    std::vector<std::thread> workers;
    workers.reserve(n_threads);
    for (int tid = 0; tid < n_threads; ++tid) {
        workers.emplace_back([&, tid]() {
            pin_current_thread(cpu_ids[static_cast<size_t>(tid)]);
            bool sense = false;

            const size_t chunk = (n + n_threads - 1) / n_threads;
            const size_t lo = static_cast<size_t>(tid) * chunk;
            const size_t hi = std::min(n, lo + chunk);

            // First-touch init
            for (size_t i = lo; i < hi; ++i) {
                a.ptr[i] = 1.0;
                b.ptr[i] = 2.0;
                c.ptr[i] = 0.0;
            }
            barrier.wait_spin_with_sense(sense);

            // Warmup triad
            for (size_t i = lo; i < hi; ++i) {
                a.ptr[i] = b.ptr[i] + scalar * c.ptr[i];
            }
            barrier.wait_spin_with_sense(sense);

            double local_sink = 0.0;
            for (int it = 0; it < iterations; ++it) {
                // 1. Pure Read (matches decode weight-streaming traffic without RFO writes)
                barrier.wait_spin_with_sense(sense);
                auto tr0 = Clock::now();
#if defined(__x86_64__) || defined(_M_X64)
                if (use_avx2_fma) local_sink += stream_pure_read_avx2(a.ptr, lo, hi);
                else local_sink += stream_pure_read_scalar(a.ptr, lo, hi);
#else
                (void)use_avx2_fma;
                local_sink += stream_pure_read_scalar(a.ptr, lo, hi);
#endif
                barrier.wait_spin_with_sense(sense);
                if (tid == 0) {
                    double s = std::chrono::duration<double>(Clock::now() - tr0).count();
                    if (s < best_read_s.load()) best_read_s.store(s);
                }

                // 2. Copy
                barrier.wait_spin_with_sense(sense);
                auto t0 = Clock::now();
                for (size_t i = lo; i < hi; ++i) {
                    c.ptr[i] = a.ptr[i];
                }
                barrier.wait_spin_with_sense(sense);
                if (tid == 0) {
                    double s = std::chrono::duration<double>(Clock::now() - t0).count();
                    if (s < best_copy_s.load()) best_copy_s.store(s);
                }

                // 3. Regular write-allocate Triad
                barrier.wait_spin_with_sense(sense);
                auto t1 = Clock::now();
                for (size_t i = lo; i < hi; ++i) {
                    a.ptr[i] = b.ptr[i] + scalar * c.ptr[i];
                }
                barrier.wait_spin_with_sense(sense);
                if (tid == 0) {
                    double s = std::chrono::duration<double>(Clock::now() - t1).count();
                    if (s < best_triad_s.load()) best_triad_s.store(s);
                }

                // 4. Non-temporal streaming-store Triad (eliminates RFO)
                barrier.wait_spin_with_sense(sense);
                auto t2 = Clock::now();
#if defined(__x86_64__) || defined(_M_X64)
                if (use_avx2_fma) stream_triad_nt_avx2(a.ptr, b.ptr, c.ptr, scalar, lo, hi);
                else {
                    for (size_t i = lo; i < hi; ++i) a.ptr[i] = b.ptr[i] + scalar * c.ptr[i];
                }
#else
                for (size_t i = lo; i < hi; ++i) a.ptr[i] = b.ptr[i] + scalar * c.ptr[i];
#endif
                barrier.wait_spin_with_sense(sense);
                if (tid == 0) {
                    double s = std::chrono::duration<double>(Clock::now() - t2).count();
                    if (s < best_triad_nt_s.load()) best_triad_nt_s.store(s);
                }
            }
            if (local_sink == -123456.789) sink_total.store(local_sink);
        });
    }
    for (auto& w : workers) w.join();
    (void)sink_total.load();

    double read_bytes = 1.0 * static_cast<double>(n) * sizeof(double);
    double copy_bytes = 2.0 * static_cast<double>(n) * sizeof(double);
    double triad_bytes = 3.0 * static_cast<double>(n) * sizeof(double);
    pt.read_gbps = read_bytes / best_read_s.load() / 1e9;
    pt.copy_gbps = copy_bytes / best_copy_s.load() / 1e9;
    pt.triad_gbps = triad_bytes / best_triad_s.load() / 1e9;
    pt.triad_nt_gbps = triad_bytes / best_triad_nt_s.load() / 1e9;
    pt.temp_after_c = read_current_package_temp_c();
    return pt;
}

double bench_single_core_fma_gflops(int cpu_id, int outer_iters, bool use_avx2_fma) {
    double gflops = 0.0;
    std::thread t([&]() {
        pin_current_thread(cpu_id);
#if defined(__x86_64__) || defined(_M_X64)
        if (use_avx2_fma) {
            gflops = bench_packed_fma_avx2_gflops(outer_iters);
            return;
        }
#else
        (void)use_avx2_fma;
#endif
        volatile float sink = 0.0f;
        float a0 = 1.01f, a1 = 1.02f, a2 = 1.03f, a3 = 1.04f;
        float a4 = 1.05f, a5 = 1.06f, a6 = 1.07f, a7 = 1.08f;
        const float m = 1.00001f;
        const float b = 0.00001f;

        auto t0 = Clock::now();
        constexpr int inner = 4096;
        for (int o = 0; o < outer_iters; ++o) {
            for (int i = 0; i < inner; ++i) {
                a0 = a0 * m + b;
                a1 = a1 * m + b;
                a2 = a2 * m + b;
                a3 = a3 * m + b;
                a4 = a4 * m + b;
                a5 = a5 * m + b;
                a6 = a6 * m + b;
                a7 = a7 * m + b;
            }
        }
        double sec = std::chrono::duration<double>(Clock::now() - t0).count();
        sink = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
        (void)sink;
        double flops = static_cast<double>(outer_iters) * inner * 8.0 * 2.0;
        gflops = (sec > 0.0) ? (flops / sec / 1e9) : 0.0;
    });
    t.join();
    return gflops;
}

BarrierBench bench_barriers(const std::vector<int>& cpus, bool has_waitpkg, int iters) {
    BarrierBench bb;
    int n_threads = static_cast<int>(std::min<size_t>(4, cpus.size()));
    if (n_threads < 2) {
        bb.recommended_barrier = "single-thread";
        return bb;
    }

    auto measure = [&](int mode) -> double {
        SenseBarrier b(n_threads);
        std::vector<std::thread> workers;
        double elapsed_ns = 0.0;
        for (int tid = 0; tid < n_threads; ++tid) {
            workers.emplace_back([&, tid]() {
                pin_current_thread(cpus[static_cast<size_t>(tid)]);
                bool sense = false;
                auto t0 = Clock::now();
                for (int i = 0; i < iters; ++i) {
                    if (mode == 0) {
                        b.wait_spin_with_sense(sense);
                    } else if (mode == 1) {
#if defined(__x86_64__) && KETTLE_HAS_WAITPKG_INTRINSIC
                        b.wait_tpause_with_sense(sense);
#else
                        b.wait_spin_with_sense(sense);
#endif
                    } else {
                        b.wait_cv();
                    }
                }
                if (tid == 0) {
                    elapsed_ns = std::chrono::duration<double, std::nano>(Clock::now() - t0).count();
                }
            });
        }
        for (auto& w : workers) w.join();
        return elapsed_ns / static_cast<double>(iters);
    };

    bb.spin_pause_ns = measure(0);
#if defined(__x86_64__) && KETTLE_HAS_WAITPKG_INTRINSIC
    if (has_waitpkg) {
        bb.waitpkg_tpause_ns = measure(1);
    }
#else
    (void)has_waitpkg;
#endif
    bb.cv_futex_ns = measure(2);

    bb.recommended_barrier = "pause";
    if (bb.waitpkg_tpause_ns > 0.0 && bb.waitpkg_tpause_ns <= bb.spin_pause_ns * 1.35) {
        bb.recommended_barrier = "waitpkg-tpause";
    }
    return bb;
}

bool check_thermal(double abort_c, TrueLineReport& rep, const std::string& stage) {
    double t = read_current_package_temp_c();
    if (t > rep.peak_observed_temp_c) rep.peak_observed_temp_c = t;
    if (t >= 0.0 && t >= abort_c) {
        rep.thermal_aborted = true;
        std::ostringstream oss;
        oss << "CPU package temperature reached " << t << " C (limit " << abort_c
            << " C) during " << stage
            << ". Aborting TrueLine sweep immediately — inspect cooling/pump before retrying.";
        rep.thermal_abort_reason = oss.str();
        return false;
    }
    return true;
}

std::vector<int> take_first(const std::vector<int>& v, size_t n) {
    n = std::min(n, v.size());
    return std::vector<int>(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(n));
}

} // namespace

std::vector<int> select_optimal_decode_cpus(const std::vector<StreamPoint>& points,
                                            double knee_fraction,
                                            size_t min_threads) {
    auto metric = [](const StreamPoint& p) {
        return (p.read_gbps > 0.0) ? p.read_gbps : p.triad_gbps;
    };

    double peak = 0.0;
    for (const auto& p : points) {
        if (!p.use_hugepages) continue;
        if (metric(p) > peak) peak = metric(p);
    }
    if (peak <= 0.0) return {};

    double target = peak * knee_fraction;
    auto search = [&](size_t floor_threads) -> const StreamPoint* {
        const StreamPoint* best = nullptr;
        for (const auto& p : points) {
            if (!p.use_hugepages || p.cpu_ids.size() < floor_threads) continue;
            if (metric(p) < target) continue;
            if (!best || p.cpu_ids.size() < best->cpu_ids.size() ||
                (p.cpu_ids.size() == best->cpu_ids.size() && metric(p) > metric(*best))) {
                best = &p;
            }
        }
        return best;
    };

    const StreamPoint* best = search(min_threads);
    if (!best) best = search(1);
    return best ? best->cpu_ids : std::vector<int>{};
}

TrueLineReport run_trueline_sweep(const HardwareProfile& hw, const TrueLineOptions& opts) {
    TrueLineReport rep;
    auto p_cores = hw.physical_p_cores(true);
    auto e_cores = hw.physical_e_cores(true);
    auto all_cores = hw.all_physical_cores(true);

    rep.optimal_decode_cpus = p_cores;
    rep.optimal_prefill_cpus = all_cores;
    if (hw.isa.waitpkg) {
        rep.barrier.recommended_barrier = "waitpkg-tpause";
    }

    if (!opts.run_benchmarks || p_cores.empty()) {
        return rep;
    }

    if (!check_thermal(opts.thermal_abort_c, rep, "pre-flight check")) {
        return rep;
    }

    // Auto-scale each STREAM array strictly above total on-die SRAM (L2 + L3)
    const size_t sram_mib = (hw.cache.total_on_die_sram_bytes + (1024ULL * 1024 - 1)) / (1024ULL * 1024);
    const size_t mib = opts.quick
        ? std::max<size_t>(32, sram_mib + 16)
        : std::max<size_t>(opts.array_mib, std::max<size_t>(64, sram_mib * 2));
    const size_t array_bytes = mib * 1024ULL * 1024ULL;
    const int iters = opts.quick ? 3 : opts.iterations;
    const bool use_avx2_fma = hw.isa.avx2 && hw.isa.fma;

    auto record_point = [&](const StreamPoint& pt) {
        rep.stream_points.push_back(pt);
        if (pt.triad_gbps > rep.peak_dram_gbps) rep.peak_dram_gbps = pt.triad_gbps;
        if (pt.read_gbps > rep.peak_read_gbps) rep.peak_read_gbps = pt.read_gbps;
        if (pt.triad_nt_gbps > rep.peak_triad_nt_gbps) rep.peak_triad_nt_gbps = pt.triad_nt_gbps;
        if (pt.temp_after_c > rep.peak_observed_temp_c) rep.peak_observed_temp_c = pt.temp_after_c;
    };

    std::vector<size_t> p_counts;
    for (size_t c : {1ul, 2ul, 4ul, 6ul, 8ul, 10ul, 12ul, 16ul}) {
        if (c < p_cores.size()) p_counts.push_back(c);
    }
    p_counts.push_back(p_cores.size());
    if (opts.quick && p_counts.size() > 3) {
        p_counts = {1ul, std::max<size_t>(2, p_cores.size() / 2), p_cores.size()};
    }

    for (size_t c : p_counts) {
        auto subset = take_first(p_cores, c);
        std::string label = std::to_string(c) + "P";
        auto pt = bench_stream_point(label, subset, true, use_avx2_fma, array_bytes, iters);
        record_point(pt);
        if (!check_thermal(opts.thermal_abort_c, rep, "STREAM " + label)) return rep;
    }

    // THP comparison at max P-cores
    double max_p_thp = rep.stream_points.back().triad_gbps;
    auto no_thp_pt = bench_stream_point(std::to_string(p_cores.size()) + "P (noTHP)",
                                        p_cores, false, use_avx2_fma, array_bytes, iters);
    rep.stream_points.push_back(no_thp_pt);
    if (no_thp_pt.triad_gbps > 0.0) {
        rep.thp_speedup_pct = ((max_p_thp - no_thp_pt.triad_gbps) / no_thp_pt.triad_gbps) * 100.0;
    }
    if (!check_thermal(opts.thermal_abort_c, rep, "STREAM noTHP")) return rep;

    // Hybrid P+E scaling points
    if (hw.is_hybrid && !e_cores.empty()) {
        std::vector<int> p_plus_half_e = p_cores;
        size_t half_e = std::max<size_t>(1, e_cores.size() / 2);
        auto e_half = take_first(e_cores, half_e);
        p_plus_half_e.insert(p_plus_half_e.end(), e_half.begin(), e_half.end());
        auto pt1 = bench_stream_point(std::to_string(p_cores.size()) + "P+" + std::to_string(half_e) + "E",
                                      p_plus_half_e, true, use_avx2_fma, array_bytes, iters);
        record_point(pt1);
        if (!check_thermal(opts.thermal_abort_c, rep, "STREAM " + pt1.label)) return rep;

        auto pt2 = bench_stream_point(std::to_string(p_cores.size()) + "P+" + std::to_string(e_cores.size()) + "E",
                                      all_cores, true, use_avx2_fma, array_bytes, iters);
        record_point(pt2);
        if (!check_thermal(opts.thermal_abort_c, rep, "STREAM " + pt2.label)) return rep;
    }

#if defined(__linux__)
    const size_t min_decode_threads = 1;
#else
    const size_t min_decode_threads = std::min<size_t>(4, p_cores.size());
#endif
    auto selected = select_optimal_decode_cpus(rep.stream_points, 0.96, min_decode_threads);
    if (!selected.empty()) rep.optimal_decode_cpus = selected;
    rep.optimal_prefill_cpus = all_cores;

    // P:E compute ratio microbench (packed AVX2 FMA reflects real SIMD GEMM throughput)
    if (hw.is_hybrid && !p_cores.empty() && !e_cores.empty()) {
        int outer = opts.quick ? 2000 : 8000;
        rep.pe_ratio.pcore_gflops = bench_single_core_fma_gflops(p_cores.front(), outer, use_avx2_fma);
        rep.pe_ratio.ecore_gflops = bench_single_core_fma_gflops(e_cores.front(), outer, use_avx2_fma);
        if (rep.pe_ratio.ecore_gflops > 0.0) {
            rep.pe_ratio.p_to_e_ratio = rep.pe_ratio.pcore_gflops / rep.pe_ratio.ecore_gflops;
        }
        rep.pe_ratio.measured = true;
        if (!check_thermal(opts.thermal_abort_c, rep, "P:E FMA ratio")) return rep;
    }

    // Barrier shootout
    int b_iters = opts.quick ? 2000 : 10000;
    rep.barrier = bench_barriers(rep.optimal_decode_cpus, hw.isa.waitpkg, b_iters);
    check_thermal(opts.thermal_abort_c, rep, "barrier shootout");

    return rep;
}

} // namespace kettle
