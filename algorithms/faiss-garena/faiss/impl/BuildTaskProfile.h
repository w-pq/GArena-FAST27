#pragma once

#include <faiss/impl/ProducerConsumerDistanceComputer.h>
#include <cstdlib>
#include <fstream>
#include <stdexcept>

namespace faiss {

// Independent profiling pass for Fig. 13. Sample the same sources for each
// configuration and both algorithms. Accumulate locally inside each insertion
// to keep timer updates off the inter-worker contention path.
struct BuildTaskProfile {
    const char* path = std::getenv("GARENA_FIG13_PROFILE");
    std::atomic<uint64_t> count{0}, total_ns{0};
    OperationTimingStats sums;

    bool selected(storage_idx_t id) const {
        return path && (uint32_t(id) * 2654435761u >> 25) == 0;
    }

    void save() const {
        if (!path) return;
        std::ofstream out;
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out.open(path);
        out << "{\"sample_modulus\":128,\"tasks\":" << count.load()
            << ",\"total_ns\":" << total_ns.load()
            << ",\"distance_ns\":" << sums.distance_ns.load()
            << ",\"read_ns\":" << sums.cache_read_ns.load()
            << ",\"write_ns\":" << sums.cache_write_ns.load() << "}\n";
        out.close();
    }
};

struct InsertionSample {
    BuildTaskProfile& profile;
    OperationTimingStats local;
    bool active;
    std::chrono::steady_clock::time_point start;
    InsertionSample(BuildTaskProfile& p, storage_idx_t id)
            : profile(p), active(p.selected(id)) {
        if (active) start = std::chrono::steady_clock::now();
    }
    OperationTimingStats* timers(OperationTimingStats* fallback) {
        return active ? &local : fallback;
    }
    ~InsertionSample() {
        if (!active) return;
        profile.total_ns.fetch_add(elapsed_ns(start), std::memory_order_relaxed);
        profile.count.fetch_add(1, std::memory_order_relaxed);
        profile.sums.distance_ns.fetch_add(local.distance_ns.load(), std::memory_order_relaxed);
        profile.sums.cache_read_ns.fetch_add(local.cache_read_ns.load(), std::memory_order_relaxed);
        profile.sums.cache_write_ns.fetch_add(local.cache_write_ns.load(), std::memory_order_relaxed);
    }
};

} // namespace faiss
