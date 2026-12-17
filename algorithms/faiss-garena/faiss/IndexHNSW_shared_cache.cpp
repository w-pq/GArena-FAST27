/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Shared cache mode: all configs are built in parallel, all configs
// read AND write a shared distance cache protected by per-vector shared_mutex.
// This demonstrates the contention cost of multi-reader/multi-writer access
// compared to the zero-contention single-writer/multi-reader design (queue mode).
//
// To create real contention: we flatten the (vector, config) pairs into a single
// OMP parallel loop so different OMP threads process different configs for the
// same vector concurrently, competing on the per-vector shared_mutex.

#include <faiss/IndexHNSW.h>

#include <omp.h>
#include <string>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <algorithm>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <atomic>
#include <chrono>

#include <faiss/impl/BuildTaskProfile.h>
#include <faiss/impl/Fig13Placement.h>
#include <faiss/impl/PackedVectorCache.h>
#include <faiss/impl/AuxIndexStructures.h>
#include <faiss/impl/FaissAssert.h>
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

// DistanceComputer that reads from and writes to a shared cache protected
// by a shared_mutex. Multiple configs can read concurrently, but writes
// require exclusive access.
class SharedCacheDistanceComputer : public DistanceComputer {
public:
    SharedCacheDistanceComputer(
            DistanceComputer* dc,
            PerVectorCache& cache,
            std::shared_mutex& mtx,
            CacheStats& stats,
            bool record_stats,
            OperationTimingStats* timing)
            : dc_(dc), cache_(cache), mtx_(mtx),
              stats_(stats), record_stats_(record_stats), timing_(timing) {}

    ~SharedCacheDistanceComputer() override {
        delete dc_;
    }

    void set_query(const float* x) override {
        dc_->set_query(x);
    }

    float operator()(idx_t i) override {
        // Read path: shared lock
        const auto read_begin = timing_start(timing_);
        {
            std::shared_lock<std::shared_mutex> rlock(mtx_);
            auto it = cache_.find(i);
            if (it != cache_.end()) {
                if (record_stats_) {
                    stats_.hits++;
                    stats_.total++;
                }
                if (timing_) timing_->cache_read_ns.fetch_add(
                        elapsed_ns(read_begin), std::memory_order_relaxed);
                return it->second;
            }
        }
        if (timing_) timing_->cache_read_ns.fetch_add(
                elapsed_ns(read_begin), std::memory_order_relaxed);
        // Cache miss: compute distance
        const auto distance_begin = timing_start(timing_);
        float dist = (*dc_)(i);
        if (timing_) timing_->distance_ns.fetch_add(
                elapsed_ns(distance_begin), std::memory_order_relaxed);
        // Write path: exclusive lock
        const auto write_begin = timing_start(timing_);
        {
            std::unique_lock<std::shared_mutex> wlock(mtx_);
            cache_.try_emplace(i, dist);
        }
        if (timing_) timing_->cache_write_ns.fetch_add(
                elapsed_ns(write_begin), std::memory_order_relaxed);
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
        bool hit0 = false, hit1 = false, hit2 = false, hit3 = false;

        // Read path: shared lock for all 4 lookups
        const auto read_begin = timing_start(timing_);
        {
            std::shared_lock<std::shared_mutex> rlock(mtx_);
            auto it0 = cache_.find(idx0);
            auto it1 = cache_.find(idx1);
            auto it2 = cache_.find(idx2);
            auto it3 = cache_.find(idx3);

            if ((hit0 = (it0 != cache_.end()))) dis0 = it0->second;
            if ((hit1 = (it1 != cache_.end()))) dis1 = it1->second;
            if ((hit2 = (it2 != cache_.end()))) dis2 = it2->second;
            if ((hit3 = (it3 != cache_.end()))) dis3 = it3->second;
        }
        if (timing_) timing_->cache_read_ns.fetch_add(
                elapsed_ns(read_begin), std::memory_order_relaxed);

        if (record_stats_) {
            stats_.total += 4;
            if (hit0) stats_.hits++;
            if (hit1) stats_.hits++;
            if (hit2) stats_.hits++;
            if (hit3) stats_.hits++;
        }

        // Compute misses
        const auto distance_begin = timing_start(timing_);
        if (!hit0) dis0 = (*dc_)(idx0);
        if (!hit1) dis1 = (*dc_)(idx1);
        if (!hit2) dis2 = (*dc_)(idx2);
        if (!hit3) dis3 = (*dc_)(idx3);
        if (timing_ && (!hit0 || !hit1 || !hit2 || !hit3))
            timing_->distance_ns.fetch_add(
                    elapsed_ns(distance_begin), std::memory_order_relaxed);

        // Write misses back: exclusive lock
        if (!hit0 || !hit1 || !hit2 || !hit3) {
            const auto write_begin = timing_start(timing_);
            std::unique_lock<std::shared_mutex> wlock(mtx_);
            if (!hit0) cache_.try_emplace(idx0, dis0);
            if (!hit1) cache_.try_emplace(idx1, dis1);
            if (!hit2) cache_.try_emplace(idx2, dis2);
            if (!hit3) cache_.try_emplace(idx3, dis3);
            if (timing_) timing_->cache_write_ns.fetch_add(
                    elapsed_ns(write_begin), std::memory_order_relaxed);
        }
    }

    float symmetric_dis(idx_t i, idx_t j) override {
        return dc_->symmetric_dis(i, j);
    }

private:
    DistanceComputer* dc_;
    PerVectorCache& cache_;
    std::shared_mutex& mtx_;
    CacheStats& stats_;
    bool record_stats_;
    OperationTimingStats* timing_;
};

} // namespace

void hnsw_add_vertices_shared_cache(
        std::vector<IndexHNSW*>& indexes,
        size_t n0,
        size_t n,
        const float* x,
        bool verbose,
        int num_threads,
        bool analysis_mode,
        bool enable_stats,
        double max_progress,
        BuildStats* out_stats,
        bool fig13_march) {
    if (n == 0) return;

    size_t d = indexes[0]->d;
    size_t ntotal = n0 + n;
    size_t num_configs = indexes.size();
    double t0 = getmillisecs();
    OperationTimingStats operation_timings;
    BuildTaskProfile profile;
    Fig13Placement placement(fig13_march, num_threads);

    // Prepare levels (shared across all indexes)
    int max_level = indexes[0]->hnsw.prepare_level_tab(n, false);
    for (size_t i = 1; i < num_configs; ++i) {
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
        printf("[shared_cache] Building %zu indexes in parallel with shared MRMW cache\n",
               num_configs);
        printf("[shared_cache] Dataset: %zu vectors, %zu dimensions, %d threads\n",
               n, d, num_threads);
    }

    // Shared cache: one PerVectorCache per source vector ID, protected by shared_mutex.
    std::vector<PerVectorCache> shared_cache(ntotal);
    std::vector<std::shared_mutex> cache_mutexes(ntotal);

    // Keep the original config-major OpenMP scheduling and the per-operation
    // R/W locks. Overlapping visits to a source share one active table. Only
    // the first visitor restores it and the last one may release its storage.
    const char* option = std::getenv("GARENA_PACKED_SHARED_CACHE");
    const bool packed = option && std::strcmp(option, "1") == 0;
    std::vector<PackedVectorCache> saved(packed ? ntotal : 0);
    std::vector<size_t> visitors(packed ? ntotal : 0, 0);
    if (packed) printf("[shared_cache] Packed storage with per-source R/W locks\n");

    // Prepare locks for all indexes
    std::vector<std::vector<omp_lock_t>> locks(num_configs);
    for (size_t i = 0; i < num_configs; ++i) {
        locks[i].resize(ntotal);
        for (size_t j = 0; j < ntotal; ++j)
            omp_init_lock(&locks[i][j]);
    }

    // Bucket sort points by level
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

    // Progress tracking
    std::atomic<size_t> processed_vectors(0);

    // Cache stats (atomic for thread safety)
    std::atomic<size_t> total_hits(0);
    std::atomic<size_t> total_queries(0);

    // We use OMP (not std::thread) because HNSW::add_with_locks uses
    // #pragma omp critical for entry_point initialization.

    { // perform add
        int i1 = n;

        for (int pt_level = max_level; pt_level >= 0; pt_level--) {
            int i0 = i1 - hist[pt_level];
            int points_in_level = i1 - i0;

            // Tasks are laid out config-by-config (not interleaved):
            //   [config 0: V0..Vn-1] [config 1: V0..Vn-1] [config 2: V0..Vn-1]
            // With dynamic scheduling, config 0 tasks are consumed first,
            // giving later configs a warm cache from earlier configs' writes.
            // At config boundaries, tasks from different configs overlap
            // across threads, creating real shared_mutex contention.
            long total_tasks = (long)points_in_level * (long)num_configs;

            std::atomic<bool> interrupt{false};

#pragma omp parallel if (total_tasks > 100) num_threads(num_threads)
            {
                Fig13Placement::Scope affinity(placement, omp_get_thread_num());
                VisitedTable vt(ntotal);
                size_t local_hits = 0, local_total = 0;

#pragma omp for schedule(dynamic, 1)
                for (long task_idx = 0; task_idx < total_tasks; task_idx++) {
                    if (interrupt) continue;

                    size_t config_id = task_idx / (long)points_in_level;
                    int vector_offset = task_idx % (long)points_in_level;
                    int i = i0 + vector_offset;
                    storage_idx_t pt_id = order[i];

                    InsertionSample sample(profile, pt_id);
                    if (packed) {
                        const auto begin = timing_start(sample.timers(nullptr));
                        std::unique_lock<std::shared_mutex> guard(cache_mutexes[pt_id]);
                        if (visitors[pt_id]++ == 0)
                            saved[pt_id].load(shared_cache[pt_id]);
                        if (sample.active) sample.local.cache_read_ns += elapsed_ns(begin);
                    }
                    CacheStats task_stats;
                    auto base_dc = storage_distance_computer(
                            indexes[config_id]->storage);
                    base_dc->set_query(x + (pt_id - n0) * d);
                    SharedCacheDistanceComputer sc_dc(
                            base_dc, shared_cache[pt_id],
                            cache_mutexes[pt_id],
                            task_stats, enable_stats,
                            sample.timers(analysis_mode ? &operation_timings : nullptr));

                    indexes[config_id]->hnsw.add_with_locks(
                            sc_dc, pt_level, pt_id,
                            locks[config_id], vt, false);
                    vt.advance();

                    if (packed) {
                        const auto begin = timing_start(sample.timers(nullptr));
                        std::unique_lock<std::shared_mutex> guard(cache_mutexes[pt_id]);
                        if (--visitors[pt_id] == 0) {
                            saved[pt_id].store(shared_cache[pt_id]);
                            PerVectorCache().swap(shared_cache[pt_id]);
                        }
                        if (sample.active) sample.local.cache_write_ns += elapsed_ns(begin);
                    }

                    if (enable_stats && config_id > 0) {
                        local_hits += task_stats.hits;
                        local_total += task_stats.total;
                    }

                    if (config_id == num_configs - 1) {
                        size_t current = processed_vectors.fetch_add(1) + 1;
                        double pct = (double)current * 100.0 / n;
                        if (max_progress < 100.0 && pct >= max_progress) {
                            interrupt = true;
                        }
                    }
                }

                if (enable_stats) {
                    total_hits.fetch_add(local_hits);
                    total_queries.fetch_add(local_total);
                }
            }

            placement.check();
            double current_percent =
                    (double)processed_vectors.load() * 100.0 / n;
            if (current_percent >= max_progress) break;

            if (verbose) {
                double elapsed = (getmillisecs() - t0) / 1000.0;
                printf("[shared_cache] Finished level %d (%d points), %.1f s elapsed\n",
                       pt_level, points_in_level, elapsed);
            }

            i1 = i0;
        }
    }

    // Cleanup locks
    for (size_t i = 0; i < num_configs; ++i) {
        for (size_t j = 0; j < ntotal; ++j)
            omp_destroy_lock(&locks[i][j]);
    }

    // Estimate cache memory
    size_t total_cache_entries = 0;
    for (size_t i = 0; i < ntotal; ++i)
        total_cache_entries += packed ? saved[i].count : shared_cache[i].size();

    double total_time = (getmillisecs() - t0) / 1000.0;
    profile.save();
    printf("\n=== Shared Cache (MRMW) Build Summary ===\n");
    printf("Dataset size: %zu vectors\n", n);
    printf("Number of indexes: %zu\n", num_configs);
    printf("Build threads: %d\n", num_threads);
    printf("Total build time: %.3f s\n", total_time);
    printf("Cache entries: %zu (est. %.2f MB)\n",
           total_cache_entries, total_cache_entries * 20.0 / 1024 / 1024);
    if (enable_stats && total_queries.load() > 0) {
        printf("Overall cache hit rate: %.2f%% (%zu/%zu)\n",
               (double)total_hits.load() * 100.0 / total_queries.load(),
               total_hits.load(), total_queries.load());
    }
    if (out_stats) {
        const size_t hits = total_hits.load(std::memory_order_relaxed);
        const size_t queries = total_queries.load(std::memory_order_relaxed);
        out_stats->total_build_time_ms = total_time * 1000.0;
        out_stats->total_cache_hits = hits;
        out_stats->total_cache_queries = queries;
        out_stats->cache_hit_ratio = queries
                ? static_cast<double>(hits) / queries
                : 0.0;
        out_stats->peak_cache_count = ntotal;
        out_stats->peak_cache_entries = total_cache_entries;
        out_stats->distance_compute_time_ms =
                operation_timings.distance_ns.load(std::memory_order_relaxed) / 1e6;
        out_stats->cache_read_time_ms =
                operation_timings.cache_read_ns.load(std::memory_order_relaxed) / 1e6;
        out_stats->cache_write_time_ms =
                operation_timings.cache_write_ns.load(std::memory_order_relaxed) / 1e6;
    }
}

} // namespace faiss
