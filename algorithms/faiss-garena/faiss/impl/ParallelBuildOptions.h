/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// -*- c++ -*-

#pragma once

#include <string>
#include <stdexcept>

namespace faiss {

/// Build method for parallel multi-config index construction.
/// Determines how distance computations are shared between configs.
enum class ParallelBuildMethod {
    /// Producer-consumer with per-vector distance cache (default).
    /// The producer config computes and records distances; consumers
    /// reuse them from a lock-free queue.
    QUEUE_BASED,

    /// Each config builds independently with its own private cache.
    /// Higher memory usage but zero contention.
    PRIVATE_CACHE,

    /// Producer-consumer queue structure without cache reuse.
    /// Used as a controlled baseline to measure queue overhead.
    QUEUE_NO_CACHE,

    /// Sequential build with a persistent global cache (never evicted).
    /// Theoretical upper bound for cache hit ratio.
    GLOBAL_CACHE,

    /// All configs built in parallel with a shared mutex-protected cache.
    /// Demonstrates contention cost of multi-reader/multi-writer.
    SHARED_CACHE,
};

/// Options controlling parallel build behavior for HNSW.
struct ParallelBuildOptions {
    ParallelBuildMethod method = ParallelBuildMethod::QUEUE_BASED;

    /// Number of build threads. 0 = auto-detect (omp_get_max_threads).
    int num_threads = 0;

    /// Per-vector cache capacity (max entries per cache).
    /// 0 = unlimited (cache all distances encountered).
    size_t cache_capacity = 0;

    /// Maximum number of producer tasks allowed ahead of consumers.
    /// Includes producer tasks currently in flight and cached tasks waiting
    /// for, or currently undergoing, consumption.
    size_t scheduler_window = 100;

    /// Collect overlap/distance analysis data (experimental).
    bool analysis_mode = false;

    /// Collect cache hit/miss statistics.
    bool enable_stats = true;

    /// Print progress and build info to stdout.
    bool verbose = true;

    /// Stop building at this percentage (for experiments that don't need
    /// a complete index, e.g. cache hit ratio measurement).
    double max_progress = 100.0;

    /// Batch size for batched insertion (0 = single batch).
    int batch_size = 0;

    /// Path to log file for periodic hit ratio recording.
    /// Empty = disabled. Only used with QUEUE_BASED and GLOBAL_CACHE.
    std::string hit_ratio_log_path = "";

    /// Interval in seconds for hit ratio logging. 0 = disabled.
    double hit_ratio_interval = 0.0;

    /// Figure 13 only. Use the March consumer-first queue and balance
    /// workers across sockets for both implementations.
    bool fig13_march = false;
};

/// NSG-specific parallel build options.
/// Includes all common options plus KNN graph construction parameters.
struct NSGParallelBuildOptions {
    ParallelBuildMethod method = ParallelBuildMethod::QUEUE_BASED;

    int num_threads = 0;
    size_t cache_capacity = 0;
    bool enable_stats = true;
    bool verbose = true;
    double max_progress = 100.0;

    /// Whether to use distance cache (false = no-cache baseline).
    bool use_cache = true;

    /// K for initial KNN graph construction.
    int gk = 64;

    /// NNDescent parameters for KNN graph building.
    int nndescent_s = 10;
    int nndescent_r = 100;
    int nndescent_l = 0;     ///< 0 = auto (gk + 50)
    int nndescent_iter = 10;  ///< Must match IndexNSG default (10) for quality
};

/// Convert string to ParallelBuildMethod.
/// Accepted strings: "queue", "private_cache", "queue_no_cache",
/// "global_cache", "shared_cache".
/// Throws std::invalid_argument on unknown string.
inline ParallelBuildMethod parse_build_method(const std::string& s) {
    if (s == "queue" || s == "queue_based")
        return ParallelBuildMethod::QUEUE_BASED;
    if (s == "private_cache")
        return ParallelBuildMethod::PRIVATE_CACHE;
    if (s == "queue_no_cache")
        return ParallelBuildMethod::QUEUE_NO_CACHE;
    if (s == "global_cache")
        return ParallelBuildMethod::GLOBAL_CACHE;
    if (s == "shared_cache")
        return ParallelBuildMethod::SHARED_CACHE;
    throw std::invalid_argument(
            "Unknown build method: '" + s +
            "'. Expected: queue, private_cache, queue_no_cache, "
            "global_cache, shared_cache");
}

/// Convert ParallelBuildMethod to string.
inline std::string build_method_to_string(ParallelBuildMethod m) {
    switch (m) {
        case ParallelBuildMethod::QUEUE_BASED:
            return "queue";
        case ParallelBuildMethod::PRIVATE_CACHE:
            return "private_cache";
        case ParallelBuildMethod::QUEUE_NO_CACHE:
            return "queue_no_cache";
        case ParallelBuildMethod::GLOBAL_CACHE:
            return "global_cache";
        case ParallelBuildMethod::SHARED_CACHE:
            return "shared_cache";
    }
    return "unknown";
}
/// Build statistics collected during parallel HNSW construction.
/// Populated by parallel build functions when enable_stats=true.
struct BuildStats {
    double total_build_time_ms = 0.0;      ///< Total build time in milliseconds
    double cache_hit_ratio = 0.0;          ///< Cache hit ratio (0.0 to 1.0)
    size_t total_cache_hits = 0;           ///< Total number of cache hits
    size_t total_cache_queries = 0;        ///< Total number of cache queries
    size_t peak_scheduler_backlog = 0;     ///< Peak producer lead, including in-flight work
    size_t produced_tasks = 0;             ///< Producer tasks completed
    size_t consumed_tasks = 0;             ///< Cached tasks consumed
    size_t window_throttles = 0;           ///< Production attempts blocked by scheduler window
    size_t empty_polls = 0;                 ///< Worker iterations with no available task
    double worker_idle_time_ms = 0.0;       ///< Sum of worker backoff time
    double barrier_wait_time_ms = 0.0;      ///< Main-thread level barrier wait time
    size_t peak_cache_count = 0;            ///< Peak resident per-vector cache objects
    size_t peak_cache_entries = 0;          ///< Peak resident distance-cache entries
    double distance_compute_time_ms = 0.0;  ///< Summed distance-computation time
    double cache_read_time_ms = 0.0;        ///< Summed cache lookup/lock time
    double cache_write_time_ms = 0.0;       ///< Summed cache insertion/lock time
};


} // namespace faiss
