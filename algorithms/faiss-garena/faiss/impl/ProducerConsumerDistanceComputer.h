#pragma once

#include <faiss/impl/DistanceComputer.h>
#include <faiss/impl/HNSW.h>
#include "absl/container/flat_hash_map.h"
#include <unordered_map>
#include <atomic>
#include <chrono>

namespace faiss {

using storage_idx_t = HNSW::storage_idx_t;
using PerVectorCache = absl::flat_hash_map<storage_idx_t, float>;

struct CacheStats {
    size_t hits = 0;
    size_t total = 0;
    size_t skipped_inserts = 0;
};

struct OperationTimingStats {
    std::atomic<uint64_t> distance_ns{0};
    std::atomic<uint64_t> cache_read_ns{0};
    std::atomic<uint64_t> cache_write_ns{0};
};

inline uint64_t elapsed_ns(std::chrono::steady_clock::time_point begin) {
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - begin).count());
}

// Untimed builds should not call clock_gettime on every lookup or miss.
inline std::chrono::steady_clock::time_point timing_start(const OperationTimingStats* timing) {
    return timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
}

class TimedDistanceComputer : public DistanceComputer {
public:
    TimedDistanceComputer(DistanceComputer* dc, OperationTimingStats* timing)
            : dc_(dc), timing_(timing) {}
    ~TimedDistanceComputer() override { delete dc_; }
    void set_query(const float* x) override { dc_->set_query(x); }
    float operator()(idx_t i) override {
        const auto begin = std::chrono::steady_clock::now();
        float value = (*dc_)(i);
        timing_->distance_ns.fetch_add(elapsed_ns(begin), std::memory_order_relaxed);
        return value;
    }
    void distances_batch_4(idx_t i0, idx_t i1, idx_t i2, idx_t i3,
            float& d0, float& d1, float& d2, float& d3) override {
        const auto begin = std::chrono::steady_clock::now();
        dc_->distances_batch_4(i0, i1, i2, i3, d0, d1, d2, d3);
        timing_->distance_ns.fetch_add(elapsed_ns(begin), std::memory_order_relaxed);
    }
    float symmetric_dis(idx_t i, idx_t j) override {
        const auto begin = std::chrono::steady_clock::now();
        float value = dc_->symmetric_dis(i, j);
        timing_->distance_ns.fetch_add(elapsed_ns(begin), std::memory_order_relaxed);
        return value;
    }
private:
    DistanceComputer* dc_;
    OperationTimingStats* timing_;
};

// Cache memory counters
struct CacheMemoryStats {
    size_t current_memory_bytes = 0;      // Bytes in caches waiting for consumers
    size_t peak_memory_bytes = 0;         // Peak memory usage in bytes
    size_t total_cache_entries_processed = 0;  // Total cache entries processed
    size_t active_cache_count = 0;        // Caches waiting for consumers
    
    // Estimate the size of a single PerVectorCache.
    static size_t estimate_cache_memory(size_t cache_size, size_t cache_capacity) {
        // Memory model for absl::flat_hash_map
        // - Each entry stores a storage_idx_t key and a float value.
        // - The load factor and bucket layout add hash table overhead.
        // Budget 20 bytes per entry, including 8 for the key, 4 for the value and 8 for overhead.
        // Estimate current usage from the entry count, which may be below capacity.
        return cache_size * 20;
    }
    
    // Estimate maximum memory usage from cache capacity.
    static size_t estimate_max_cache_memory(size_t cache_capacity) {
        // Each cache holds at most cache_capacity entries at roughly 20 bytes each.
        return cache_capacity * 20;
    }
    
    // Account for a cache entering the queue.
    void add_cache_memory(size_t cache_size) {
        size_t cache_memory = estimate_cache_memory(cache_size, 0);
        current_memory_bytes += cache_memory;
        active_cache_count++;
        total_cache_entries_processed += cache_size;
        
        // Update the peak.
        if (current_memory_bytes > peak_memory_bytes) {
            peak_memory_bytes = current_memory_bytes;
        }
    }
    
    // Subtract memory after consuming a cache.
    void remove_cache_memory(size_t cache_size) {
        size_t cache_memory = estimate_cache_memory(cache_size, 0);
        if (current_memory_bytes >= cache_memory) {
            current_memory_bytes -= cache_memory;
        } else {
            current_memory_bytes = 0;  // Prevent underflow.
        }
        if (active_cache_count > 0) {
            active_cache_count--;
        }
    }
    
    // Update the live memory estimate from the queue size.
    void update_memory_from_queue_size(size_t queue_size, size_t cache_capacity) {
        // Assume each queued cache is at capacity.
        size_t estimated_memory = queue_size * estimate_max_cache_memory(cache_capacity);
        current_memory_bytes = estimated_memory;
        active_cache_count = queue_size;
        
        // Update the peak.
        if (current_memory_bytes > peak_memory_bytes) {
            peak_memory_bytes = current_memory_bytes;
        }
    }
    
    // Reset current usage when clearing the window.
    void reset_current_memory() {
        current_memory_bytes = 0;
        active_cache_count = 0;
    }
};

// A DistanceComputer that records the distances it computes.
class RecordingDistanceComputer : public DistanceComputer {
public:
    explicit RecordingDistanceComputer(
            DistanceComputer* dc,
            size_t initial_capacity = 0,
            bool enable_distance_count = false,
            OperationTimingStats* timing = nullptr)
            : dc_(dc), capacity_(initial_capacity), skipped_inserts_(0),
              enable_distance_count_(enable_distance_count), distance_compute_count_(0),
              timing_(timing) {
        if (capacity_ > 0) {
            cache.reserve(capacity_);
        }
    }

    ~RecordingDistanceComputer() override {
        delete dc_;
    }

    void set_query(const float* x) override {
        dc_->set_query(x);
    }

    float operator()(idx_t i) override {
        if (enable_distance_count_) {
            distance_compute_count_++;
        }
        const auto distance_begin = timing_start(timing_);
        float dist = (*dc_)(i);
        if (timing_) timing_->distance_ns.fetch_add(
                elapsed_ns(distance_begin), std::memory_order_relaxed);
        const auto write_begin = timing_start(timing_);
        if (capacity_ == 0 || cache.size() < capacity_) {
            cache.try_emplace(i, dist);
        } else {
            skipped_inserts_++;
        }
        if (timing_) timing_->cache_write_ns.fetch_add(
                elapsed_ns(write_begin), std::memory_order_relaxed);
        return dist;
    }

    // Batch distance computations and cache inserts to reduce hash table lookups.
    void distances_batch_4(
            const idx_t idx0,
            const idx_t idx1,
            const idx_t idx2,
            const idx_t idx3,
            float& dis0,
            float& dis1,
            float& dis2,
            float& dis3) override {
        // Compute the distances in a batch first.
        const auto distance_begin = timing_start(timing_);
        dc_->distances_batch_4(idx0, idx1, idx2, idx3, dis0, dis1, dis2, dis3);
        if (timing_) timing_->distance_ns.fetch_add(
                elapsed_ns(distance_begin), std::memory_order_relaxed);
        
        if (enable_distance_count_) {
            distance_compute_count_ += 4;  // Compute four distances at once.
        }
        
        // Insert the batch into the cache.
        const auto write_begin = timing_start(timing_);
        if (capacity_ == 0 || cache.size() < capacity_) {
            cache.try_emplace(idx0, dis0);
            if (capacity_ == 0 || cache.size() < capacity_) {
                cache.try_emplace(idx1, dis1);
                if (capacity_ == 0 || cache.size() < capacity_) {
                    cache.try_emplace(idx2, dis2);
                    if (capacity_ == 0 || cache.size() < capacity_) {
                        cache.try_emplace(idx3, dis3);
                    } else {
                        skipped_inserts_++;
                    }
                } else {
                    skipped_inserts_++;
                }
            } else {
                skipped_inserts_++;
            }
        } else {
            skipped_inserts_++;
        }
        if (timing_) timing_->cache_write_ns.fetch_add(
                elapsed_ns(write_begin), std::memory_order_relaxed);
    }

    float symmetric_dis(idx_t i, idx_t j) override {
        return dc_->symmetric_dis(i, j);
    }

    PerVectorCache cache;
    size_t get_skipped_inserts() const {
        return skipped_inserts_;
    }
    
    // Return the distance computation count for profiling.
    size_t get_distance_compute_count() const {
        return distance_compute_count_;
    }

private:
    DistanceComputer* dc_;
    size_t capacity_;
    size_t skipped_inserts_;
    bool enable_distance_count_;  // Enable distance computation counting.
    size_t distance_compute_count_;  // Number of distance computations
    OperationTimingStats* timing_;
};

// A DistanceComputer that uses a cache of precomputed distances and tracks hit
// rate.
class CachedDistanceComputer : public DistanceComputer {
public:
    explicit CachedDistanceComputer(
            DistanceComputer* dc,
            const PerVectorCache& cache,
            bool enable_stats = true,
            OperationTimingStats* timing = nullptr)
            : dc_(dc), cache_(cache), enable_stats_(enable_stats), timing_(timing) {}

    ~CachedDistanceComputer() override {
        delete dc_;
    }

    void set_query(const float* x) override {
        dc_->set_query(x);
    }

    float operator()(idx_t i) override {
        const auto read_begin = timing_start(timing_);
        auto it = cache_.find(i);
        if (timing_) timing_->cache_read_ns.fetch_add(
                elapsed_ns(read_begin), std::memory_order_relaxed);
        if (it != cache_.end()) {
            if (enable_stats_) {
                stats.hits++;
                stats.total++;
            }
            return it->second;
        }
        // Compute the distance on a cache miss.
        if (enable_stats_) {
            stats.total++;
        }
        const auto distance_begin = timing_start(timing_);
        float value = (*dc_)(i);
        if (timing_) timing_->distance_ns.fetch_add(
                elapsed_ns(distance_begin), std::memory_order_relaxed);
        return value;
    }

    // Reuse cached distances when processing a batch.
    // Probe the cache in batches to reduce lookups and use the underlying batch operation.
    void distances_batch_4(
            const idx_t idx0,
            const idx_t idx1,
            const idx_t idx2,
            const idx_t idx3,
            float& dis0,
            float& dis1,
            float& dis2,
            float& dis3) override {
        // Look up the batch in the cache.
        const auto read_begin = timing_start(timing_);
        auto it0 = cache_.find(idx0);
        auto it1 = cache_.find(idx1);
        auto it2 = cache_.find(idx2);
        auto it3 = cache_.find(idx3);
        if (timing_) timing_->cache_read_ns.fetch_add(
                elapsed_ns(read_begin), std::memory_order_relaxed);
        
        // Fill in the distances found in the cache.
        bool hit0 = (it0 != cache_.end());
        bool hit1 = (it1 != cache_.end());
        bool hit2 = (it2 != cache_.end());
        bool hit3 = (it3 != cache_.end());
        
        if (hit0) dis0 = it0->second;
        if (hit1) dis1 = it1->second;
        if (hit2) dis2 = it2->second;
        if (hit3) dis3 = it3->second;
        
        // Update counters when statistics are enabled.
        if (enable_stats_) {
            stats.total += 4;
            if (hit0) stats.hits++;
            if (hit1) stats.hits++;
            if (hit2) stats.hits++;
            if (hit3) stats.hits++;
        }
        
        // Compute only the missing distances.
        if (!hit0 || !hit1 || !hit2 || !hit3) {
            if (!hit0 && !hit1 && !hit2 && !hit3) {
                // Use the underlying batch operation if all lookups miss.
                const auto distance_begin = timing_start(timing_);
                dc_->distances_batch_4(idx0, idx1, idx2, idx3, dis0, dis1, dis2, dis3);
                if (timing_) timing_->distance_ns.fetch_add(
                        elapsed_ns(distance_begin), std::memory_order_relaxed);
            } else {
                // On partial hits, compute only the missing distances.
                const auto distance_begin = timing_start(timing_);
                if (!hit0) dis0 = (*dc_)(idx0);
                if (!hit1) dis1 = (*dc_)(idx1);
                if (!hit2) dis2 = (*dc_)(idx2);
                if (!hit3) dis3 = (*dc_)(idx3);
                if (timing_) timing_->distance_ns.fetch_add(
                        elapsed_ns(distance_begin), std::memory_order_relaxed);
            }
        }
    }

    float symmetric_dis(idx_t i, idx_t j) override {
        return dc_->symmetric_dis(i, j);
    }

    CacheStats stats;

private:
    DistanceComputer* dc_;
    const PerVectorCache& cache_;
    bool enable_stats_;
    OperationTimingStats* timing_;
};

} // namespace faiss
