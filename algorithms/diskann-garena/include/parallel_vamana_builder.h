// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.
// Extended by: Parallel Vamana Builder - Queue-based Producer-Consumer pattern

#pragma once

#include <vector>
#include <string>
#include <memory>
#include <atomic>
#include <cstdint>
#include <cstddef>

#include "distance.h"
#include "distance_cache.h"
#include "index.h"

namespace diskann
{

// A single Vamana index configuration
struct VamanaConfig
{
    uint32_t R;     // max degree (indexingRange)
    uint32_t L;     // build search list size (indexingQueueSize)
    float alpha;    // pruning factor

    VamanaConfig() : R(64), L(100), alpha(1.2f)
    {
    }
    VamanaConfig(uint32_t r, uint32_t l, float a = 1.2f) : R(r), L(l), alpha(a)
    {
    }
};

// Result of a parallel build
struct ParallelBuildResult
{
    double total_build_time_s;       // wall-clock time for all configs built together
    double cache_hit_ratio;          // overall cache hit ratio
    size_t total_cache_hits;         // total cache hits across all consumers
    size_t total_cache_queries;      // total cache queries
    size_t skipped_cache_inserts;    // producer distances not retained due to capacity
    double average_cache_entries;    // average retained distances per producer node
    size_t peak_queue_depth;         // maximum queued per-node caches
    size_t producer_config_idx;      // which config was selected as producer
    bool success;

    ParallelBuildResult() : total_build_time_s(0), cache_hit_ratio(0), total_cache_hits(0),
                            total_cache_queries(0), skipped_cache_inserts(0), average_cache_entries(0),
                            peak_queue_depth(0), producer_config_idx(0), success(false)
    {
    }
};

// Internal state for each index being built
template <typename T> struct IndexState
{
    std::unique_ptr<Index<T>> index;
    VamanaConfig config;
};

// The parallel Vamana builder implementing Producer-Consumer distance cache reuse
template <typename T> class ParallelVamanaBuilder
{
  public:
    // data: aligned data pointer (num_points * aligned_dim)
    // dim: original dimension
    // aligned_dim: ROUND_UP(dim, 8)
    ParallelVamanaBuilder(const T *data, size_t num_points, size_t dim, size_t aligned_dim, Metric metric,
                          const std::vector<VamanaConfig> &configs, uint32_t num_threads, size_t cache_capacity,
                          uint32_t initial_search_l = 0, uint32_t query_threads = 0,
                          size_t max_pending_caches = 0);

    // Build several graphs over the same full-precision and precomputed PQ stores.
    ParallelVamanaBuilder(std::shared_ptr<AbstractDataStore<T>> data_store,
                          std::shared_ptr<AbstractDataStore<T>> pq_data_store, size_t num_points, size_t dim,
                          size_t num_pq_chunks, Metric metric, const std::vector<VamanaConfig> &configs,
                          uint32_t num_threads, size_t cache_capacity, uint32_t initial_search_l = 0,
                          uint32_t query_threads = 0, size_t max_pending_caches = 0);

    ~ParallelVamanaBuilder();

    // Run the parallel build
    ParallelBuildResult build();

    // After build, search a query on a specific config's index
    // Returns (hops, distance_computations)
    std::pair<uint32_t, uint32_t> search(size_t config_idx, const T *query, size_t K, uint32_t search_L,
                                         uint32_t *result_ids, float *result_dists = nullptr);

    // Save a specific config's graph to disk (DiskANN format)
    void save(size_t config_idx, const std::string &prefix);

    // Get number of configs
    size_t num_configs() const
    {
        return _configs.size();
    }

    // Get config by index
    const VamanaConfig &get_config(size_t idx) const
    {
        return _configs[idx];
    }

  private:
    void parallel_link();
    void prepare_index(IndexState<T> &state);
    void build_node(IndexState<T> &state, uint32_t node, DistanceRecorder *recorder,
                    DistanceCacheLookup *cache_lookup, typename Index<T>::BuildStageProfile *build_profile = nullptr);
    void cleanup_index(IndexState<T> &state);

    // Data
    const T *_data;
    std::shared_ptr<AbstractDataStore<T>> _shared_data_store;
    std::shared_ptr<AbstractDataStore<T>> _shared_pq_data_store;
    size_t _num_points;
    size_t _dim;
    size_t _aligned_dim;
    size_t _num_pq_chunks = 0;
    Metric _metric;
    // Configs and index states
    std::vector<VamanaConfig> _configs;
    std::vector<IndexState<T>> _indexes;
    size_t _producer_idx; // which config is the producer

    // Build parameters
    uint32_t _num_threads;
    uint32_t _initial_search_l;
    uint32_t _query_threads;
    size_t _cache_capacity;
    size_t _max_pending_caches;

    // Global statistics
    GlobalCacheStats _global_stats;
    std::atomic<size_t> _skipped_cache_inserts{0};
    std::atomic<size_t> _total_cache_entries{0};
    std::atomic<size_t> _produced_caches{0};
    std::atomic<size_t> _peak_queue_depth{0};

};

} // namespace diskann
