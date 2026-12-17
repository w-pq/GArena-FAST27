/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// -*- c++ -*-

#pragma once

#include <memory>
#include <vector>

#include <faiss/IndexHNSW.h>
#include <faiss/impl/ParallelBuildOptions.h>
#include <faiss/impl/ProducerConsumerDistanceComputer.h>

namespace faiss {

/// Search parameters that specify which config's graph to search.
struct SearchParametersHNSWParallel : SearchParametersHNSW {
    /// Index of the config to search (0-based).
    int config_index = 0;

    ~SearchParametersHNSWParallel() override {}
};

/** Multi-configuration HNSW index builder and container.
 *
 * Holds multiple IndexHNSW instances (one per config) that share
 * the same storage (vector data). Calling add() triggers parallel
 * construction of all configs using distance cache reuse.
 *
 * Usage:
 *   IndexHNSWParallel idx(128, METRIC_L2);
 *   idx.add_config({32, 200});  // M=32, efConstruction=200
 *   idx.add_config({64, 400});  // M=64, efConstruction=400
 *   idx.build_options.method = ParallelBuildMethod::QUEUE_BASED;
 *   idx.build_options.num_threads = 32;
 *   idx.add(n, vectors);        // parallel build
 *   idx.search(nq, queries, k, D, I);  // searches config 0 by default
 */
struct IndexHNSWParallel : Index {
    /// A single HNSW build configuration.
    struct Config {
        int M;               ///< Number of connections per layer
        int efConstruction;  ///< Size of dynamic candidate list during build

        Config() : M(32), efConstruction(128) {}
        Config(int m, int efc) : M(m), efConstruction(efc) {}
    };

    // ---------------------------------------------------------------
    // Construction
    // ---------------------------------------------------------------

    explicit IndexHNSWParallel(
            int d = 0,
            MetricType metric = METRIC_L2);

    ~IndexHNSWParallel() override;

    // ---------------------------------------------------------------
    // Configuration management (call before add())
    // ---------------------------------------------------------------

    /// Add a single config.
    void add_config(const Config& config);

    /// Add multiple configs at once.
    void add_configs(const std::vector<Config>& configs);

    /// Remove all configs (resets state for reconfiguration).
    void clear_configs();

    /// Number of configs.
    size_t num_configs() const { return configs_.size(); }

    /// Get config by index.
    const Config& get_config(size_t i) const;

    // ---------------------------------------------------------------
    // Build options (set before calling add())
    // ---------------------------------------------------------------

    ParallelBuildOptions build_options;

    // ---------------------------------------------------------------
    // Index interface
    // ---------------------------------------------------------------

    /// Parallel-build all configs on the given vectors.
    /// Vectors are stored once (shared storage), graphs are built per-config.
    /// Can only be called once (or after reset()).
    void add(idx_t n, const float* x) override;

    /// Trains the storage if needed (no-op for Flat storage).
    void train(idx_t n, const float* x) override;

    /// Search on the config specified by SearchParametersHNSWParallel::config_index.
    /// If params is nullptr or not SearchParametersHNSWParallel, searches config 0.
    void search(
            idx_t n,
            const float* x,
            idx_t k,
            float* distances,
            idx_t* labels,
            const SearchParameters* params = nullptr) const override;

    /// Reset all state (configs are preserved, indexes and data cleared).
    void reset() override;

    // ---------------------------------------------------------------
    // Index access
    // ---------------------------------------------------------------

    /// Direct read-only access to a built index.
    const IndexHNSW* get_index(size_t config_idx) const;

    /// Direct mutable access to a built index.
    IndexHNSW* get_index(size_t config_idx);

    /// Extract an index (transfers ownership to caller).
    /// The extracted IndexHNSW will own its storage copy.
    /// After extraction, get_index(config_idx) returns nullptr.
    IndexHNSW* extract_index(size_t config_idx);

    /// Whether the index has been built (add() has been called).
    bool is_built() const { return built_; }

    // ---------------------------------------------------------------
    // Build statistics
    // ---------------------------------------------------------------

    using BuildStats = faiss::BuildStats;  // Re-export from ParallelBuildOptions
    
    // Note: Original IndexHNSWParallel::BuildStats also had CacheMemoryStats memory_stats;
    // This is now available directly from the parallel build functions

    const BuildStats& get_build_stats() const { return build_stats_; }

private:
    std::vector<Config> configs_;
    std::vector<IndexHNSW*> indexes_;  // owned, one per config
    Index* storage_ = nullptr;         // shared flat storage, owned
    BuildStats build_stats_;
    bool built_ = false;

    /// Dispatch to the appropriate free function based on build_options.method.
    /// Accumulates cache stats into build_stats_ if enable_stats is true.
    void dispatch_build(
            int n0,
            int batch_n,
            const float* x,
            int num_threads,
            double max_progress);
};

} // namespace faiss
