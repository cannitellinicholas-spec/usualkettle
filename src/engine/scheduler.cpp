#include "kettle/scheduler.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <set>
#include <thread>
#include <unordered_map>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#elif defined(__APPLE__)
#include <mach/mach.h>
#include <mach/thread_act.h>
#include <mach/thread_policy.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <sys/resource.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#if !defined(_MSC_VER)
#include <cpuid.h>
#endif
#endif

namespace kettle {
namespace {

inline bool cpu_supports_waitpkg() noexcept {
#if defined(__x86_64__) && !defined(_MSC_VER)
    if (__get_cpuid_max(0, nullptr) < 7) return false;
    unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
    __get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx);
    return (ecx & (1u << 5)) != 0;
#else
    return false;
#endif
}

void pin_thread(int cpu_id) {
#if defined(__linux__)
    if (cpu_id < 0) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu_id, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &set);
#elif defined(__APPLE__)
    // Mach pri=8 yields cleanly to pri=20..31 GPU/Vulkan/Metal threads while avoiding pri=4 disk throttle.
    (void)pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, -12);
    (void)setiopolicy_np(IOPOL_TYPE_DISK, IOPOL_SCOPE_THREAD, IOPOL_DEFAULT);
#if defined(__x86_64__)
    if (cpu_id >= 0) {
        thread_affinity_policy_data_t policy{};
        policy.affinity_tag = static_cast<integer_t>(0x100 + cpu_id);
        (void)thread_policy_set(pthread_mach_thread_np(pthread_self()),
                                THREAD_AFFINITY_POLICY,
                                reinterpret_cast<thread_policy_t>(&policy),
                                THREAD_AFFINITY_POLICY_COUNT);
    }
#else
    (void)cpu_id;
#endif
#else
    (void)cpu_id;
#endif
}

inline void relax_pause() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#elif defined(__aarch64__) || defined(__arm64__)
    asm volatile("yield" ::: "memory");
#endif
}

#if defined(__x86_64__) && KETTLE_HAS_WAITPKG_INTRINSIC
__attribute__((target("waitpkg")))
inline void relax_tpause() {
    // C0.1 low-power wake-on-event (~1200 TSC cycles max window) avoids C0.2 blind-sleep thrash.
    _tpause(1, __rdtsc() + 1200);
}
#endif

struct alignas(64) WorkerSlotCmd {
    WorkRange range{};
    int worker_idx = 0;
    std::atomic<uint64_t> target_epoch{0};
    std::atomic<bool> parked{false};
    std::mutex mu;
    std::condition_variable cv;
};

// Single pinned worker team owning EXACTLY one OS thread per unique logical CPU.
// Each slot has its own cache-line-aligned command word + condition_variable so
// 6P/7P decode dispatches NEVER wake idle E-cores!
class SingleHybridTeam {
public:
    using TaskFn = std::function<void(size_t begin, size_t end, int worker_idx)>;

    SingleHybridTeam(const std::vector<int>& all_cpus, bool use_waitpkg)
        : all_cpus_(all_cpus), use_waitpkg_(use_waitpkg) {
        const size_t n = all_cpus_.size();
        if (n == 0) return;
        slots_.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            cpu_to_slot_[all_cpus_[i]] = i;
            slots_.push_back(std::make_unique<WorkerSlotCmd>());
        }
        if (n <= 1) return;

        threads_.reserve(n - 1);
        for (size_t slot = 1; slot < n; ++slot) {
            threads_.emplace_back([this, slot]() { worker_loop(slot); });
        }
    }

    ~SingleHybridTeam() {
        if (threads_.empty()) return;
        stop_.store(true, std::memory_order_seq_cst);
        for (size_t slot = 1; slot < slots_.size(); ++slot) {
            auto& s = *slots_[slot];
            std::lock_guard<std::mutex> lock(s.mu);
            s.cv.notify_one();
        }
        for (auto& t : threads_) t.join();
    }

    void run(const std::vector<int>& active_cpus,
             const std::vector<WorkRange>& ranges,
             const TaskFn& fn) {
        if (all_cpus_.empty() || active_cpus.empty() || ranges.empty()) return;

        // If only 1 active worker, run directly on caller thread (avoid waking anybody).
        if (active_cpus.size() == 1 || threads_.empty()) {
            pin_thread(active_cpus.front());
            for (const auto& r : ranges) {
                if (r.end > r.begin) fn(r.begin, r.end, 0);
            }
            return;
        }

        WorkRange main_range{};
        bool main_has_work = false;
        int main_widx = 0;
        std::vector<size_t> bg_slots;
        bg_slots.reserve(active_cpus.size());
        const uint64_t next_epoch = ++dispatch_seq_;

        for (size_t i = 0; i < active_cpus.size() && i < ranges.size(); ++i) {
            if (ranges[i].end <= ranges[i].begin) continue;
            auto it = cpu_to_slot_.find(active_cpus[i]);
            if (it == cpu_to_slot_.end()) continue;
            size_t slot = it->second;
            if (slot == 0) {
                main_range = ranges[i];
                main_has_work = true;
                main_widx = static_cast<int>(i);
            } else {
                auto& s = *slots_[slot];
                s.range = ranges[i];
                s.worker_idx = static_cast<int>(i);
                bg_slots.push_back(slot);
            }
        }

        // If only main thread ended up with work, execute inline.
        if (bg_slots.empty()) {
            pin_thread(all_cpus_.front());
            if (main_has_work) fn(main_range.begin, main_range.end, main_widx);
            return;
        }

        active_fn_ = &fn;
        done_count_.store(static_cast<int>(bg_slots.size()), std::memory_order_release);

        // Wake ONLY participating background slots; non-participating cores stay asleep!
        for (size_t slot : bg_slots) {
            auto& s = *slots_[slot];
            s.target_epoch.store(next_epoch, std::memory_order_seq_cst);
            if (s.parked.load(std::memory_order_seq_cst)) {
                std::lock_guard<std::mutex> lock(s.mu);
                s.cv.notify_one();
            }
        }

        // Execute slot 0 on caller thread.
        pin_thread(all_cpus_.front());
        if (main_has_work) {
            fn(main_range.begin, main_range.end, main_widx);
        }

        // Hardware WAITPKG C0.1 (_tpause) / _mm_pause spin wait only on the active barrier.
        while (done_count_.load(std::memory_order_acquire) != 0) {
            wait_step();
        }
        active_fn_ = nullptr;
    }

private:
    void wait_step() const {
#if defined(__x86_64__) && KETTLE_HAS_WAITPKG_INTRINSIC
        if (use_waitpkg_) {
            relax_tpause();
            return;
        }
#endif
        relax_pause();
    }

    void worker_loop(size_t slot) {
        pin_thread(all_cpus_[slot]);
        auto& s = *slots_[slot];
        uint64_t seen = 0;
        while (true) {
            // Brief spin for low-latency consecutive dispatches (e.g. layer-to-layer decode),
            // then park cleanly on per-slot condition_variable so idle cores stay at 0%!
            bool woke = false;
#if defined(__APPLE__)
            constexpr int kPreParkSpins = 64;
#else
            constexpr int kPreParkSpins = 2000;
#endif
            for (int spins = 0; spins < kPreParkSpins; ++spins) {
                if (s.target_epoch.load(std::memory_order_acquire) != seen ||
                    stop_.load(std::memory_order_acquire)) {
                    woke = true;
                    break;
                }
                wait_step();
            }
            if (!woke) {
                std::unique_lock<std::mutex> lock(s.mu);
                s.parked.store(true, std::memory_order_seq_cst);
                if (s.target_epoch.load(std::memory_order_seq_cst) == seen &&
                    !stop_.load(std::memory_order_seq_cst)) {
                    s.cv.wait(lock, [&]() {
                        return s.target_epoch.load(std::memory_order_acquire) != seen ||
                               stop_.load(std::memory_order_acquire);
                    });
                }
                s.parked.store(false, std::memory_order_relaxed);
            }

            if (stop_.load(std::memory_order_acquire)) return;
            const uint64_t cur = s.target_epoch.load(std::memory_order_acquire);
            if (cur == seen) continue;
            seen = cur;

            const WorkRange r = s.range;
            const int widx = s.worker_idx;
            const TaskFn* fn = active_fn_;
            if (fn && r.end > r.begin) {
                (*fn)(r.begin, r.end, widx);
            }
            done_count_.fetch_sub(1, std::memory_order_acq_rel);
        }
    }

    std::vector<int> all_cpus_;
    std::unordered_map<int, size_t> cpu_to_slot_;
    bool use_waitpkg_ = false;
    std::vector<std::thread> threads_;
    std::vector<std::unique_ptr<WorkerSlotCmd>> slots_;
    const TaskFn* active_fn_ = nullptr;
    uint64_t dispatch_seq_ = 0;

    alignas(64) std::atomic<int> done_count_{0};
    alignas(64) std::atomic<bool> stop_{false};
};

} // namespace

std::vector<WorkRange> partition_weighted_ranges(size_t total_units,
                                                 size_t grain,
                                                 const std::vector<int>& worker_cpus,
                                                 const std::vector<int>& p_core_ids,
                                                 double pe_ratio,
                                                 bool weighted) {
    std::vector<WorkRange> out(worker_cpus.size());
    if (worker_cpus.empty() || total_units == 0) return out;
    if (grain == 0) grain = 1;

    std::set<int> p_set(p_core_ids.begin(), p_core_ids.end());
    const size_t n_workers = worker_cpus.size();
    const size_t n_blocks = (total_units + grain - 1) / grain;

    double w_sum = 0.0;
    std::vector<double> weights(n_workers, 1.0);
    for (size_t i = 0; i < n_workers; ++i) {
        bool is_p = p_set.empty() || (p_set.count(worker_cpus[i]) != 0);
        out[i].is_pcore = is_p;
        weights[i] = (weighted && is_p) ? std::max(1.0, pe_ratio) : 1.0;
        w_sum += weights[i];
    }

    double cum_w = 0.0;
    size_t prev_blk = 0;
    for (size_t i = 0; i < n_workers; ++i) {
        cum_w += weights[i];
        size_t next_blk = (i + 1 == n_workers)
                              ? n_blocks
                              : static_cast<size_t>(std::llround((cum_w / w_sum) * static_cast<double>(n_blocks)));
        next_blk = std::clamp(next_blk, prev_blk, n_blocks);
        out[i].begin = std::min(total_units, prev_blk * grain);
        out[i].end = std::min(total_units, next_blk * grain);
        prev_blk = next_blk;
    }
    return out;
}

struct HybridPool::Impl {
    std::mutex mu;
    std::vector<int> all_cpus;
    std::vector<int> p_only_cpus;
    SingleHybridTeam team;

    Impl(const SchedulerConfig& cfg, bool waitpkg_on)
        : all_cpus(build_union_cpus(cfg)),
          p_only_cpus(extract_p_only(cfg)),
          team(all_cpus, waitpkg_on) {}

    static std::vector<int> build_union_cpus(const SchedulerConfig& cfg) {
        std::vector<int> u = cfg.decode_cpus;
        std::set<int> seen(u.begin(), u.end());
        for (int c : cfg.prefill_cpus) {
            if (seen.insert(c).second) u.push_back(c);
        }
        if (u.empty()) u.push_back(0);
        return u;
    }

    static std::vector<int> extract_p_only(const SchedulerConfig& cfg) {
        if (cfg.p_core_ids.empty()) return cfg.decode_cpus;
        std::set<int> p_set(cfg.p_core_ids.begin(), cfg.p_core_ids.end());
        std::vector<int> out;
        for (int cpu : cfg.prefill_cpus) {
            if (p_set.count(cpu)) out.push_back(cpu);
        }
        return out.empty() ? cfg.decode_cpus : out;
    }
};

HybridPool::HybridPool(const SchedulerConfig& cfg)
    : decode_cpus_(cfg.decode_cpus),
      prefill_cpus_(cfg.prefill_cpus),
      p_core_ids_(cfg.p_core_ids),
      pe_ratio_(std::max(1.0, cfg.pe_ratio)) {
#if defined(__x86_64__) && KETTLE_HAS_WAITPKG_INTRINSIC
    use_waitpkg_ = cfg.use_waitpkg && cpu_supports_waitpkg();
#else
    use_waitpkg_ = false;
#endif
    if (decode_cpus_.empty()) decode_cpus_.push_back(0);
    if (prefill_cpus_.empty()) prefill_cpus_ = decode_cpus_;
    SchedulerConfig normalized = cfg;
    normalized.decode_cpus = decode_cpus_;
    normalized.prefill_cpus = prefill_cpus_;
    impl_ = new Impl(normalized, use_waitpkg_);
}

HybridPool::~HybridPool() {
    delete impl_;
}

void HybridPool::dispatch_decode(size_t total_units,
                                 size_t grain,
                                 const std::function<void(size_t begin, size_t end, int worker_idx)>& fn) {
    if (total_units == 0) return;
    std::lock_guard<std::mutex> lock(impl_->mu);
    auto ranges = partition_weighted_ranges(total_units, grain, decode_cpus_, p_core_ids_, 1.0, false);
    impl_->team.run(decode_cpus_, ranges, fn);
}

void HybridPool::dispatch_prefill(size_t total_units,
                                  size_t grain,
                                  const std::function<void(size_t begin, size_t end, int worker_idx)>& fn) {
    if (total_units == 0) return;
    std::lock_guard<std::mutex> lock(impl_->mu);
    auto ranges = partition_weighted_ranges(total_units, grain, prefill_cpus_, p_core_ids_, pe_ratio_, true);
    impl_->team.run(prefill_cpus_, ranges, fn);
}

void HybridPool::dispatch_prefill_uniform(size_t total_units,
                                          size_t grain,
                                          const std::function<void(size_t begin, size_t end, int worker_idx)>& fn) {
    if (total_units == 0) return;
    std::lock_guard<std::mutex> lock(impl_->mu);
    auto ranges = partition_weighted_ranges(total_units, grain, prefill_cpus_, p_core_ids_, 1.0, false);
    impl_->team.run(prefill_cpus_, ranges, fn);
}

void HybridPool::dispatch_prefill_p_only(size_t total_units,
                                         size_t grain,
                                         const std::function<void(size_t begin, size_t end, int worker_idx)>& fn) {
    if (total_units == 0) return;
    std::lock_guard<std::mutex> lock(impl_->mu);
    auto ranges = partition_weighted_ranges(total_units, grain, impl_->p_only_cpus, p_core_ids_, 1.0, false);
    impl_->team.run(impl_->p_only_cpus, ranges, fn);
}

} // namespace kettle
