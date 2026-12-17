/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Global cache mode: configs are built sequentially, all distance computations
// are stored in a persistent global cache that is never evicted.
// This serves as a "theoretical upper bound" baseline for cache hit ratio.

#include <faiss/IndexHNSW.h>

#include <omp.h>
#include <string>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <algorithm>
#include <memory>
#include <random>
#include <atomic>
#include <chrono>
#include <thread>
#include <fstream>

#include <faiss/impl/PackedVectorCache.h>
#include <faiss/impl/AuxIndexStructures.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/utils/random.h>
#include <faiss/utils/utils.h>

#include <vector>
#include <iomanip>
#include <sstream>
#include <fstream>
#include <unistd.h>

namespace faiss {

using storage_idx_t = HNSW::storage_idx_t;

DistanceComputer* storage_distance_computer(const Index* storage);

namespace {

std::string get_current_timestamp_gc() {
    auto now = std::chrono::system_clock::now();
    auto time_t = std::chrono::system_clock::to_time_t(now);
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        now.time_since_epoch()) % 1000;
    std::tm* tm_info = std::localtime(&time_t);
    char buffer[32];
    std::strftime(buffer, sizeof(buffer), "%Y-%m-%d %H:%M:%S", tm_info);
    std::ostringstream oss;
    oss << buffer << "." << std::setfill('0') << std::setw(3) << ms.count();
    return oss.str();
}

// DistanceComputer that reads from and writes to a global per-vector cache.
// The global cache is indexed by source vector ID (the vector being inserted).
// Each thread inserts a different source vector, so writes to different
// global_cache[source_id] are contention-free.
class GlobalCacheDistanceComputer : public DistanceComputer {
public:
    GlobalCacheDistanceComputer(
            DistanceComputer* dc,
            PerVectorCache& cache,
            CacheStats& stats,
            bool record_stats)
            : dc_(dc), cache_(cache), stats_(stats), record_stats_(record_stats) {}

    ~GlobalCacheDistanceComputer() override {
        delete dc_;
    }

    void set_query(const float* x) override {
        dc_->set_query(x);
    }

    float operator()(idx_t i) override {
        auto it = cache_.find(i);
        if (it != cache_.end()) {
            if (record_stats_) {
                stats_.hits++;
                stats_.total++;
            }
            return it->second;
        }
        // Cache miss: compute and write back
        float dist = (*dc_)(i);
        cache_.try_emplace(i, dist);
        if (record_stats_) {
            stats_.total++;
        }
        return dist;
    }

    void distances_batch_4(
            const idx_t idx0, const idx_t idx1,
            const idx_t idx2, const idx_t idx3,
            float& dis0, float& dis1,
            float& dis2, float& dis3) override {
        auto it0 = cache_.find(idx0);
        auto it1 = cache_.find(idx1);
        auto it2 = cache_.find(idx2);
        auto it3 = cache_.find(idx3);

        bool hit0 = (it0 != cache_.end());
        bool hit1 = (it1 != cache_.end());
        bool hit2 = (it2 != cache_.end());
        bool hit3 = (it3 != cache_.end());

        if (hit0) dis0 = it0->second;
        if (hit1) dis1 = it1->second;
        if (hit2) dis2 = it2->second;
        if (hit3) dis3 = it3->second;

        if (record_stats_) {
            stats_.total += 4;
            if (hit0) stats_.hits++;
            if (hit1) stats_.hits++;
            if (hit2) stats_.hits++;
            if (hit3) stats_.hits++;
        }

        // Compute misses
        if (!hit0 && !hit1 && !hit2 && !hit3) {
            dc_->distances_batch_4(idx0, idx1, idx2, idx3, dis0, dis1, dis2, dis3);
            cache_.try_emplace(idx0, dis0);
            cache_.try_emplace(idx1, dis1);
            cache_.try_emplace(idx2, dis2);
            cache_.try_emplace(idx3, dis3);
        } else {
            if (!hit0) { dis0 = (*dc_)(idx0); cache_.try_emplace(idx0, dis0); }
            if (!hit1) { dis1 = (*dc_)(idx1); cache_.try_emplace(idx1, dis1); }
            if (!hit2) { dis2 = (*dc_)(idx2); cache_.try_emplace(idx2, dis2); }
            if (!hit3) { dis3 = (*dc_)(idx3); cache_.try_emplace(idx3, dis3); }
        }
    }

    float symmetric_dis(idx_t i, idx_t j) override {
        return dc_->symmetric_dis(i, j);
    }

private:
    DistanceComputer* dc_;
    PerVectorCache& cache_;
    CacheStats& stats_;
    bool record_stats_;
};

} // namespace

void hnsw_add_vertices_global_cache(
        std::vector<IndexHNSW*>& indexes,
        size_t n0,
        size_t n,
        const float* x,
        bool verbose,
        int num_threads,
        bool enable_stats,
        double max_progress,
        const std::string& hit_ratio_log_path,
        double hit_ratio_interval,
        BuildStats* out_stats) {
    if (n == 0) return;

    size_t d = indexes[0]->d;
    size_t ntotal = n0 + n;
    double t0 = getmillisecs();

    // Prepare levels (shared across all indexes)
    int max_level = indexes[0]->hnsw.prepare_level_tab(n, false);
    for (size_t i = 1; i < indexes.size(); ++i) {
        indexes[i]->hnsw.levels = indexes[0]->hnsw.levels;
        indexes[i]->hnsw.offsets = indexes[0]->hnsw.offsets;
        size_t max_neighbors_size = indexes[0]->hnsw.neighbors.size();
        if (!indexes[i]->hnsw.offsets.empty()) {
            size_t last_offset = indexes[i]->hnsw.offsets.back();
            int max_level_for_index = 0;
            for (size_t j = 0; j < indexes[i]->hnsw.levels.size(); ++j) {
                if (indexes[i]->hnsw.levels[j] > max_level_for_index)
                    max_level_for_index = indexes[i]->hnsw.levels[j];
            }
            if (max_level_for_index > 0) {
                indexes[i]->hnsw.ensure_cum_nneighbor_per_level_size(max_level_for_index);
                size_t max_cum_neighbors = indexes[i]->hnsw.cum_nb_neighbors(max_level_for_index);
                size_t required_size = last_offset + max_cum_neighbors;
                if (required_size > max_neighbors_size)
                    max_neighbors_size = required_size;
            }
        }
        indexes[i]->hnsw.neighbors.resize(max_neighbors_size, -1);
    }

    if (verbose) {
        printf("[global_cache] Building %zu indexes sequentially with persistent global cache\n",
               indexes.size());
        printf("[global_cache] Dataset: %zu vectors, %zu dimensions, %d threads\n",
               n, d, num_threads);
    }

    // Global cache: one PerVectorCache per source vector ID, never evicted.
    // Indexed by pt_id (0..ntotal-1). Each thread processes different pt_ids
    // so writes are contention-free within a single config build.
    const char* packed_option = std::getenv("GARENA_PACKED_GLOBAL_CACHE");
    const bool packed = packed_option && std::strcmp(packed_option, "1") == 0;
    std::vector<PerVectorCache> global_cache(packed ? 0 : ntotal);
    std::vector<PackedVectorCache> packed_cache(packed ? ntotal : 0);
    if (packed) {
        printf("[global_cache] Packed storage, full consumer writeback\n");
    }

    // Per-config stats
    std::vector<CacheStats> per_config_stats(indexes.size());

    // Atomic counters for hit ratio logging (sampled by background thread)
    std::atomic<size_t> atomic_hits{0};
    std::atomic<size_t> atomic_total{0};
    std::atomic<size_t> atomic_config{0};

    // Background hit ratio logger. For global_cache we keep producer-phase
    // 0/0/0 rows so the CSV represents the full build timeline from t=0.
    std::atomic<bool> logger_stop{false};
    std::thread logger_thread;
    auto hit_log_start_time = std::chrono::steady_clock::steady_clock::now();
    size_t last_logged_hits = 0;
    size_t last_logged_total = 0;
    auto append_hit_ratio_sample = [&](std::chrono::steady_clock::time_point now) {
        size_t h = atomic_hits.load(std::memory_order_relaxed);
        size_t t = atomic_total.load(std::memory_order_relaxed);
        size_t c = atomic_config.load(std::memory_order_relaxed);
        size_t window_hits = h - last_logged_hits;
        size_t window_total = t - last_logged_total;
        double elapsed = std::chrono::duration<double>(now - hit_log_start_time).count();
        double ratio = t > 0 ? (double)h / t : 0.0;
        double window_ratio = window_total > 0 ? (double)window_hits / window_total : 0.0;

        std::ofstream log(hit_ratio_log_path, std::ios::app);
        if (log.is_open()) {
            log << elapsed << "," << c << "," << h << "," << t << "," << ratio << ","
                << window_hits << "," << window_total << "," << window_ratio << "\n";
        }
        last_logged_hits = h;
        last_logged_total = t;
    };
    if (!hit_ratio_log_path.empty() && hit_ratio_interval > 0) {
        std::ofstream ofs(hit_ratio_log_path, std::ios::trunc);
        if (ofs.is_open()) {
            ofs << "elapsed_s,config,hits,total,hit_ratio,window_hits,window_total,window_hit_ratio\n";
            ofs.close();
            printf("[global_cache] Hit ratio log: %s (interval: %.1f s)\n",
                   hit_ratio_log_path.c_str(), hit_ratio_interval);
        }
        logger_thread = std::thread([&]() {
            while (!logger_stop.load(std::memory_order_relaxed)) {
                std::this_thread::sleep_for(
                    std::chrono::milliseconds((int)(hit_ratio_interval * 1000)));
                if (logger_stop.load(std::memory_order_relaxed)) break;
                append_hit_ratio_sample(std::chrono::steady_clock::now());
            }
        });
    }

    // Bucket sort points by level (same as private_cache)
    std::vector<int> hist;
    std::vector<storage_idx_t> order(n);
    {
        for (size_t i = 0; i < n; i++) {
            storage_idx_t pt_id = i + n0;
            int pt_level = indexes[0]->hnsw.levels[pt_id] - 1;
            while (pt_level >= (int)hist.size()) hist.push_back(0);
            hist[pt_level]++;
        }
        std::vector<int> offsets(hist.size() + 1, 0);
        for (size_t i = 0; i + 1 < hist.size(); i++)
            offsets[i + 1] = offsets[i] + hist[i];
        for (size_t i = 0; i < n; i++) {
            storage_idx_t pt_id = i + n0;
            int pt_level = indexes[0]->hnsw.levels[pt_id] - 1;
            order[offsets[pt_level]++] = pt_id;
        }
    }

    // Build each config sequentially
    for (size_t config_id = 0; config_id < indexes.size(); ++config_id) {
        double config_t0 = getmillisecs();
        atomic_config.store(config_id, std::memory_order_relaxed);

        // Prepare locks for this config only
        std::vector<omp_lock_t> locks(ntotal);
        for (size_t j = 0; j < ntotal; ++j)
            omp_init_lock(&locks[j]);

        if (verbose) {
            int M0 = indexes[config_id]->hnsw.nb_neighbors(0);
            int M = indexes[config_id]->hnsw.cum_nneighbor_per_level.size() > 2
                    ? indexes[config_id]->hnsw.nb_neighbors(1) : M0;
            printf("[global_cache] Config %zu/%zu: M=%d, efConstruction=%d\n",
                   config_id + 1, indexes.size(), M, indexes[config_id]->hnsw.efConstruction);
        }

        // Thread-local stats that get merged at the end
        std::vector<CacheStats> thread_stats(num_threads);

        int i1 = n;

        for (int pt_level = max_level; pt_level >= 0; pt_level--) {
            int i0 = i1 - hist[pt_level];

            bool interrupt = false;
            omp_set_num_threads(num_threads);

#pragma omp parallel if (i1 > i0 + 100)
            {
                VisitedTable vt(ntotal);
                int tid = omp_get_thread_num();
                size_t local_hits = 0, local_total = 0;

#pragma omp for schedule(dynamic, 100)
                for (int i = i0; i < i1; i++) {
                    if (interrupt) continue;

                    storage_idx_t pt_id = order[i];

                    auto base_dc = storage_distance_computer(indexes[config_id]->storage);
                    base_dc->set_query(x + (pt_id - n0) * d);

                    if (config_id == 0) {
                        // Config 0 (producer): write-only, same as queue's RecordingDistanceComputer
                        RecordingDistanceComputer rec_dc(base_dc, 0 /* unlimited */);
                        indexes[config_id]->hnsw.add_with_locks(
                                rec_dc, pt_level, pt_id, locks, vt, false);
                        if (packed) {
                            packed_cache[pt_id].store(rec_dc.cache);
                        } else {
                            for (auto& [k, v] : rec_dc.cache) {
                                global_cache[pt_id].try_emplace(k, v);
                            }
                        }
                        if (enable_stats) {
                            local_total += rec_dc.cache.size();
                        }
                    } else {
                        // Subsequent configs: read from the persistent global cache
                        // and write back misses so later configs can also benefit.
                        CacheStats task_stats;
                        PerVectorCache active;
                        if (packed) {
                            packed_cache[pt_id].load(active);
                        }
                        GlobalCacheDistanceComputer cached_dc(
                                base_dc, packed ? active : global_cache[pt_id],
                                task_stats, enable_stats);
                        indexes[config_id]->hnsw.add_with_locks(
                                cached_dc, pt_level, pt_id, locks, vt, false);
                        if (packed) {
                            packed_cache[pt_id].store(active);
                        }
                        if (enable_stats) {
                            local_hits += task_stats.hits;
                            local_total += task_stats.total;
                            // Update shared counters continuously so the logger
                            // can emit accurate per-second snapshots.
                            atomic_hits.fetch_add(task_stats.hits, std::memory_order_relaxed);
                            atomic_total.fetch_add(task_stats.total, std::memory_order_relaxed);
                        }
                    }
                    vt.advance();
                }

                // Merge into thread_stats and atomics
                if (enable_stats) {
                    thread_stats[tid].hits += local_hits;
                    thread_stats[tid].total += local_total;
                }
            }

            i1 = i0;
        }

        // Merge thread stats
        for (int t = 0; t < num_threads; t++) {
            per_config_stats[config_id].hits += thread_stats[t].hits;
            per_config_stats[config_id].total += thread_stats[t].total;
        }

        for (size_t j = 0; j < ntotal; ++j)
            omp_destroy_lock(&locks[j]);

        double config_time = (getmillisecs() - config_t0) / 1000.0;
        if (verbose) {
            double hit_rate = per_config_stats[config_id].total > 0
                ? (double)per_config_stats[config_id].hits * 100.0 / per_config_stats[config_id].total
                : 0.0;
            printf("[global_cache] Config %zu done: %.3f s, hit rate: %.2f%% (%zu/%zu)\n",
                   config_id + 1, config_time, hit_rate,
                   per_config_stats[config_id].hits, per_config_stats[config_id].total);
        }
    }

    // Stop hit ratio logger and flush the final sample.
    if (logger_thread.joinable()) {
        logger_stop.store(true, std::memory_order_relaxed);
        logger_thread.join();
        append_hit_ratio_sample(std::chrono::steady_clock::now());
    }

    // Print summary
    double total_time = (getmillisecs() - t0) / 1000.0;
    size_t total_hits = 0, total_queries = 0;
    for (size_t i = 1; i < indexes.size(); ++i) {
        total_hits += per_config_stats[i].hits;
        total_queries += per_config_stats[i].total;
    }

    // Estimate global cache memory
    size_t total_cache_entries = 0;
    for (size_t i = 0; i < ntotal; ++i)
        total_cache_entries += packed ? packed_cache[i].count : global_cache[i].size();

    printf("\n=== Global Cache Build Summary ===\n");
    printf("Dataset size: %zu vectors\n", n);
    printf("Number of indexes: %zu\n", indexes.size());
    printf("Build threads: %d\n", num_threads);
    printf("Total build time: %.3f s\n", total_time);
    if (packed) {
        printf("Global cache entries: %zu (packed)\n", total_cache_entries);
    } else {
        printf("Global cache entries: %zu (est. %.2f MB)\n",
               total_cache_entries, total_cache_entries * 20.0 / 1024 / 1024);
    }
    if (total_queries > 0) {
        printf("Overall cache hit rate: %.2f%% (%zu/%zu)\n",
               (double)total_hits * 100.0 / total_queries, total_hits, total_queries);
    }
    printf("Per-config stats:\n");
    for (size_t i = 0; i < indexes.size(); ++i) {
        double hr = per_config_stats[i].total > 0
            ? (double)per_config_stats[i].hits * 100.0 / per_config_stats[i].total : 0.0;
        printf("  Config %zu: hits=%zu, total=%zu, hit_rate=%.2f%%\n",
               i, per_config_stats[i].hits, per_config_stats[i].total, hr);
    }
    if (out_stats) {
        out_stats->total_build_time_ms = total_time * 1000.0;
        out_stats->total_cache_hits = total_hits;
        out_stats->total_cache_queries = total_queries;
        out_stats->cache_hit_ratio = total_queries
                ? static_cast<double>(total_hits) / total_queries
                : 0.0;
        out_stats->peak_cache_count = ntotal;
        out_stats->peak_cache_entries = total_cache_entries;
    }
}

} // namespace faiss
