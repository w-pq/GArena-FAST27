/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <faiss/IndexHNSWParallel.h>

#include <omp.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <thread>

#include <faiss/IndexFlat.h>
#include <faiss/clone_index.h>
#include <faiss/impl/FaissAssert.h>

namespace faiss {

namespace {

double get_time_ms() {
    using namespace std::chrono;
    return duration_cast<microseconds>(
                   steady_clock::now().time_since_epoch())
                   .count() /
            1000.0;
}

} // anonymous namespace

// ---------------------------------------------------------------
// Construction / Destruction
// ---------------------------------------------------------------

IndexHNSWParallel::IndexHNSWParallel(int d, MetricType metric)
        : Index(d, metric) {}

IndexHNSWParallel::~IndexHNSWParallel() {
    reset();
}

// ---------------------------------------------------------------
// Configuration management
// ---------------------------------------------------------------

void IndexHNSWParallel::add_config(const Config& config) {
    FAISS_THROW_IF_NOT_MSG(
            !built_, "Cannot add configs after build. Call reset() first.");
    FAISS_THROW_IF_NOT_MSG(config.M > 0, "Config.M must be > 0");
    FAISS_THROW_IF_NOT_MSG(
            config.efConstruction > 0, "Config.efConstruction must be > 0");
    configs_.push_back(config);
}

void IndexHNSWParallel::add_configs(const std::vector<Config>& configs) {
    for (const auto& c : configs) {
        add_config(c);
    }
}

void IndexHNSWParallel::clear_configs() {
    FAISS_THROW_IF_NOT_MSG(
            !built_,
            "Cannot clear configs after build. Call reset() first.");
    configs_.clear();
}

const IndexHNSWParallel::Config& IndexHNSWParallel::get_config(
        size_t i) const {
    FAISS_THROW_IF_NOT_FMT(
            i < configs_.size(),
            "config_index %zu out of range [0, %zu)",
            i,
            configs_.size());
    return configs_[i];
}

// ---------------------------------------------------------------
// Index interface: add (parallel build)
// ---------------------------------------------------------------

void IndexHNSWParallel::add(idx_t n, const float* x) {
    FAISS_THROW_IF_NOT_MSG(
            !built_, "Index already built. Call reset() before re-building.");
    FAISS_THROW_IF_NOT_MSG(
            !configs_.empty(), "No configs added. Call add_config() first.");
    FAISS_THROW_IF_NOT_MSG(n > 0, "n must be > 0");
    FAISS_THROW_IF_NOT_MSG(x != nullptr, "x must not be nullptr");

    // 1. Create shared flat storage
    if (metric_type == METRIC_L2) {
        storage_ = new IndexFlatL2(d);
    } else if (metric_type == METRIC_INNER_PRODUCT) {
        storage_ = new IndexFlatIP(d);
    } else {
        storage_ = new IndexFlatL2(d);
    }
    storage_->add(n, x);

    // 2. Create per-config IndexHNSW instances sharing this storage
    indexes_.resize(configs_.size(), nullptr);
    for (size_t i = 0; i < configs_.size(); i++) {
        const auto& cfg = configs_[i];
        auto* idx = new IndexHNSW(storage_, cfg.M);
        idx->hnsw.efConstruction = cfg.efConstruction;
        idx->hnsw.set_nb_neighbors(0, 2 * cfg.M);
        idx->own_fields = false; // don't own storage (we own it)
        idx->ntotal = n;
        indexes_[i] = idx;
    }

    // 3. Determine effective thread count
    int num_threads = build_options.num_threads;
    if (num_threads <= 0) {
        num_threads = omp_get_max_threads();
    }

    // 4. Configure OpenMP based on build method
    // Queue-based methods use std::thread internally, not OpenMP
    int saved_omp_threads = omp_get_max_threads();
    if (build_options.method == ParallelBuildMethod::PRIVATE_CACHE ||
        build_options.method == ParallelBuildMethod::GLOBAL_CACHE ||
        build_options.method == ParallelBuildMethod::SHARED_CACHE) {
        omp_set_num_threads(num_threads);
    } else {
        // queue and queue_no_cache use their own thread pool
        omp_set_num_threads(1);
    }

    // 5. Build - handle batch or single-shot
    double t0 = get_time_ms();

    if (build_options.batch_size > 0 && build_options.batch_size < (int)n) {
        // Batched build
        int batch_size = build_options.batch_size;
        int num_batches = ((int)n + batch_size - 1) / batch_size;
        size_t target_vectors =
                (size_t)((build_options.max_progress / 100.0) * n);

        for (int batch_idx = 0; batch_idx < num_batches; batch_idx++) {
            int n0 = batch_idx * batch_size;
            int current_batch_size = std::min(batch_size, (int)n - n0);

            // Compute batch-local max_progress
            double batch_max_progress = 100.0;
            if ((size_t)n0 >= target_vectors) {
                break;
            } else if (target_vectors < (size_t)(n0 + current_batch_size)) {
                size_t vectors_in_batch = target_vectors - n0;
                batch_max_progress =
                        (double)vectors_in_batch * 100.0 / current_batch_size;
            }

            dispatch_build(
                    n0,
                    current_batch_size,
                    x + (size_t)n0 * d,
                    num_threads,
                    batch_max_progress);

            if (target_vectors < (size_t)(n0 + current_batch_size)) {
                break;
            }
        }
    } else {
        // Single-shot build
        dispatch_build(0, (int)n, x, num_threads, build_options.max_progress);
    }

    double t1 = get_time_ms();
    build_stats_.total_build_time_ms = t1 - t0;
    // Calculate final cache hit ratio from accumulated totals
    if (build_stats_.total_cache_queries > 0) {
        build_stats_.cache_hit_ratio = (double)build_stats_.total_cache_hits / 
                                       build_stats_.total_cache_queries;
    }
    ntotal = n;
    built_ = true;

    // Restore OpenMP state
    omp_set_num_threads(saved_omp_threads);
}

void IndexHNSWParallel::train(idx_t /*n*/, const float* /*x*/) {
    // No training needed for flat storage
}

// ---------------------------------------------------------------
// Index interface: search
// ---------------------------------------------------------------

void IndexHNSWParallel::search(
        idx_t n,
        const float* x,
        idx_t k,
        float* distances,
        idx_t* labels,
        const SearchParameters* params) const {
    FAISS_THROW_IF_NOT_MSG(built_, "Index not built yet. Call add() first.");

    // Determine which config to search
    int config_idx = 0;
    const SearchParameters* forwarded_params = params;

    if (params) {
        auto* p = dynamic_cast<const SearchParametersHNSWParallel*>(params);
        if (p) {
            config_idx = p->config_index;
            forwarded_params = p; // SearchParametersHNSWParallel inherits SearchParametersHNSW
        }
    }

    FAISS_THROW_IF_NOT_FMT(
            config_idx >= 0 && (size_t)config_idx < indexes_.size(),
            "config_index %d out of range [0, %zu)",
            config_idx,
            indexes_.size());

    const IndexHNSW* idx = indexes_[config_idx];
    FAISS_THROW_IF_NOT_MSG(
            idx != nullptr,
            "Index at config_index has been extracted. Cannot search.");

    idx->search(n, x, k, distances, labels, forwarded_params);
}

// ---------------------------------------------------------------
// Index interface: reset
// ---------------------------------------------------------------

void IndexHNSWParallel::reset() {
    for (auto* idx : indexes_) {
        if (idx) {
            idx->own_fields = false; // we own storage separately
            delete idx;
        }
    }
    indexes_.clear();

    delete storage_;
    storage_ = nullptr;

    ntotal = 0;
    built_ = false;
    build_stats_ = BuildStats();
}

// ---------------------------------------------------------------
// Index access
// ---------------------------------------------------------------

const IndexHNSW* IndexHNSWParallel::get_index(size_t config_idx) const {
    FAISS_THROW_IF_NOT_FMT(
            config_idx < indexes_.size(),
            "config_index %zu out of range [0, %zu)",
            config_idx,
            indexes_.size());
    return indexes_[config_idx];
}

IndexHNSW* IndexHNSWParallel::get_index(size_t config_idx) {
    FAISS_THROW_IF_NOT_FMT(
            config_idx < indexes_.size(),
            "config_index %zu out of range [0, %zu)",
            config_idx,
            indexes_.size());
    return indexes_[config_idx];
}

IndexHNSW* IndexHNSWParallel::extract_index(size_t config_idx) {
    FAISS_THROW_IF_NOT_MSG(built_, "Index not built yet.");
    FAISS_THROW_IF_NOT_FMT(
            config_idx < indexes_.size(),
            "config_index %zu out of range [0, %zu)",
            config_idx,
            indexes_.size());
    FAISS_THROW_IF_NOT_MSG(
            indexes_[config_idx] != nullptr,
            "Index already extracted at this config_index.");

    IndexHNSW* idx = indexes_[config_idx];

    // Clone the storage so the extracted index is self-contained
    Index* cloned_storage = clone_index(storage_);
    idx->storage = cloned_storage;
    idx->own_fields = true; // now owns its storage

    indexes_[config_idx] = nullptr;
    return idx;
}

// ---------------------------------------------------------------
// Private: dispatch to existing build functions
// ---------------------------------------------------------------

void IndexHNSWParallel::dispatch_build(
        int n0,
        int batch_n,
        const float* x,
        int num_threads,
        double max_progress) {
    // Get build options early
    bool verbose = build_options.verbose;
    bool enable_stats = build_options.enable_stats;
    size_t cache_capacity = build_options.cache_capacity;
    
    // Create BuildStats to collect from build function
    BuildStats batch_stats;
    BuildStats* stats_ptr = enable_stats ? &batch_stats : nullptr;
    // Collect raw pointers for the free function calls.
    std::vector<IndexHNSW*> ptrs(indexes_.begin(), indexes_.end());

    if (build_options.method == ParallelBuildMethod::QUEUE_BASED ||
        build_options.method == ParallelBuildMethod::QUEUE_NO_CACHE) {
        // Find the best producer: largest M, then largest efConstruction
        size_t best_idx = 0;
        int best_M = configs_[0].M;
        int best_efc = configs_[0].efConstruction;
        for (size_t i = 1; i < configs_.size(); i++) {
            if (configs_[i].M > best_M ||
                (configs_[i].M == best_M &&
                 configs_[i].efConstruction > best_efc)) {
                best_M = configs_[i].M;
                best_efc = configs_[i].efConstruction;
                best_idx = i;
            }
        }
        if (best_idx != 0) {
            std::swap(ptrs[0], ptrs[best_idx]);
        }
    }


    switch (build_options.method) {
        case ParallelBuildMethod::QUEUE_BASED:
            hnsw_add_vertices_queue_based(
                    ptrs,
                    n0,
                    batch_n,
                    x,
                    verbose,
                    num_threads,
                    cache_capacity,
                    build_options.scheduler_window,
                    build_options.analysis_mode,
                    enable_stats,
                    max_progress,
                    build_options.hit_ratio_log_path,
                    build_options.hit_ratio_interval,
                    stats_ptr,
                    build_options.fig13_march);
            break;

        case ParallelBuildMethod::PRIVATE_CACHE:
            hnsw_add_vertices_privateCache_based(
                    ptrs,
                    n0,
                    batch_n,
                    x,
                    verbose,
                    num_threads,
                    cache_capacity,
                    build_options.analysis_mode,
                    max_progress,
                    enable_stats,
                    stats_ptr);
            break;

        case ParallelBuildMethod::QUEUE_NO_CACHE:
            hnsw_add_vertices_queue_no_cache(
                    ptrs,
                    n0,
                    batch_n,
                    x,
                    verbose,
                    num_threads,
                    build_options.analysis_mode,
                    enable_stats,
                    max_progress,
                    stats_ptr);
            break;

        case ParallelBuildMethod::GLOBAL_CACHE:
            hnsw_add_vertices_global_cache(
                    ptrs,
                    n0,
                    batch_n,
                    x,
                    verbose,
                    num_threads,
                    enable_stats,
                    max_progress,
                    build_options.hit_ratio_log_path,
                    build_options.hit_ratio_interval,
                    stats_ptr);
            break;

        case ParallelBuildMethod::SHARED_CACHE:
            hnsw_add_vertices_shared_cache(
                    ptrs,
                    n0,
                    batch_n,
                    x,
                    verbose,
                    num_threads,
                    build_options.analysis_mode,
                    enable_stats,
                    max_progress,
                    stats_ptr,
                    build_options.fig13_march);
            break;

        default:
            FAISS_THROW_MSG("Unknown ParallelBuildMethod");
    }
    
    // Aggregate statistics from this batch
    if (enable_stats && stats_ptr) {
        build_stats_.total_cache_hits += batch_stats.total_cache_hits;
        build_stats_.total_cache_queries += batch_stats.total_cache_queries;
        build_stats_.peak_scheduler_backlog = std::max(
                build_stats_.peak_scheduler_backlog,
                batch_stats.peak_scheduler_backlog);
        build_stats_.produced_tasks += batch_stats.produced_tasks;
        build_stats_.consumed_tasks += batch_stats.consumed_tasks;
        build_stats_.window_throttles += batch_stats.window_throttles;
        build_stats_.empty_polls += batch_stats.empty_polls;
        build_stats_.worker_idle_time_ms += batch_stats.worker_idle_time_ms;
        build_stats_.barrier_wait_time_ms += batch_stats.barrier_wait_time_ms;
        build_stats_.distance_compute_time_ms +=
                batch_stats.distance_compute_time_ms;
        build_stats_.cache_read_time_ms += batch_stats.cache_read_time_ms;
        build_stats_.cache_write_time_ms += batch_stats.cache_write_time_ms;
        build_stats_.peak_cache_count = std::max(
                build_stats_.peak_cache_count, batch_stats.peak_cache_count);
        build_stats_.peak_cache_entries = std::max(
                build_stats_.peak_cache_entries, batch_stats.peak_cache_entries);
        // Note: cache_hit_ratio will be recalculated from totals at the end
    }
}

} // namespace faiss
