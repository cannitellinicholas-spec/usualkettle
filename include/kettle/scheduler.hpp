#pragma once

#include <cstddef>
#include <functional>
#include <vector>

namespace kettle {

enum class Phase {
    Decode,
    Prefill
};

struct SchedulerConfig {
    std::vector<int> decode_cpus;
    std::vector<int> prefill_cpus;
    std::vector<int> p_core_ids; // Used to identify P vs E within prefill_cpus
    double pe_ratio = 1.98;
    bool use_waitpkg = true;
};

struct WorkRange {
    size_t begin = 0;
    size_t end = 0;
    bool is_pcore = true;
};

// Deterministic range partitioner (exposed for unit tests and profiling).
std::vector<WorkRange> partition_weighted_ranges(size_t total_units,
                                                 size_t grain,
                                                 const std::vector<int>& worker_cpus,
                                                 const std::vector<int>& p_core_ids,
                                                 double pe_ratio,
                                                 bool weighted);

class HybridPool {
public:
    explicit HybridPool(const SchedulerConfig& cfg);
    ~HybridPool();

    HybridPool(const HybridPool&) = delete;
    HybridPool& operator=(const HybridPool&) = delete;

    void dispatch_decode(size_t total_units,
                         size_t grain,
                         const std::function<void(size_t begin, size_t end, int worker_idx)>& fn);

    void dispatch_prefill(size_t total_units,
                          size_t grain,
                          const std::function<void(size_t begin, size_t end, int worker_idx)>& fn);

    void dispatch_prefill_uniform(size_t total_units,
                                  size_t grain,
                                  const std::function<void(size_t begin, size_t end, int worker_idx)>& fn);

    void dispatch_prefill_p_only(size_t total_units,
                                 size_t grain,
                                 const std::function<void(size_t begin, size_t end, int worker_idx)>& fn);

    size_t decode_workers() const { return decode_cpus_.size(); }
    size_t prefill_workers() const { return prefill_cpus_.size(); }
    bool waitpkg_active() const { return use_waitpkg_; }

private:
    struct Impl;
    std::vector<int> decode_cpus_;
    std::vector<int> prefill_cpus_;
    std::vector<int> p_core_ids_;
    double pe_ratio_ = 1.98;
    bool use_waitpkg_ = false;
    Impl* impl_ = nullptr;
};

} // namespace kettle
