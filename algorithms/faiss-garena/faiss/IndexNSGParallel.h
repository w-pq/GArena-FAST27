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

#include <faiss/IndexNSG.h>
#include <faiss/impl/ParallelBuildOptions.h>
#include <faiss/impl/ProducerConsumerDistanceComputer.h>

namespace faiss {

/// Search parameters that specify which config's graph to search.
struct SearchParametersNSGParallel : SearchParameters {
    /// Index of the config to search (0-based).
    int config_index = 0;

    /// NSG search list size (larger = more accurate but slower).
    int search_L = 100;

    ~SearchParametersNSGParallel() override {}
};

/** Multi-configuration NSG index builder and container.
 *
 * Holds multiple IndexNSG instances (one per config) that share
 * the same storage (vector data). Calling add() triggers parallel
 * construction of all configs using distance cache reuse.
 *
 * Usage:
 *   IndexNSGParallel idx(128, METRIC_L2);
 *   idx.add_config({32, 100});  // R=32, L=100
 *   idx.add_config({64, 200});  // R=64, L=200
 *   idx.build_options.num_threads = 32;
 *   idx.add(n, vectors);        // parallel build
 */
struct IndexNSGParallel : Index {
    /// A single NSG build configuration.
    struct Config {
        int R;  ///< Maximum out-degree of the graph
        int L;  ///< Candidate pool size during graph construction

        Config() : R(32), L(100) {}
        Config(int r, int l) : R(r), L(l) {}
    };

    // ---------------------------------------------------------------
    // Construction
    // ---------------------------------------------------------------

    explicit IndexNSGParallel(
            int d = 0,
            MetricType metric = METRIC_L2);

    ~IndexNSGParallel() override;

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

    NSGParallelBuildOptions build_options;

    // ---------------------------------------------------------------
    // Index interface
    // ---------------------------------------------------------------

    /// Parallel-build all configs on the given vectors.
    void add(idx_t n, const float* x) override;

    /// Trains the storage if needed (no-op for Flat storage).
    void train(idx_t n, const float* x) override;

    /// Search on the config specified by SearchParametersNSGParallel::config_index.
    /// If params is nullptr, searches config 0.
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
    const IndexNSG* get_index(size_t config_idx) const;

    /// Direct mutable access to a built index.
    IndexNSG* get_index(size_t config_idx);

    /// Extract an index (transfers ownership to caller).
    IndexNSG* extract_index(size_t config_idx);

    /// Whether the index has been built.
    bool is_built() const { return built_; }

    // ---------------------------------------------------------------
    // Build statistics
    // ---------------------------------------------------------------

    struct BuildStats {
        double total_build_time_ms = 0.0;
        double cache_hit_ratio = 0.0;
        size_t total_cache_hits = 0;
        size_t total_cache_queries = 0;
        CacheMemoryStats memory_stats;
    };

    const BuildStats& get_build_stats() const { return build_stats_; }

private:
    std::vector<Config> configs_;
    std::vector<IndexNSG*> indexes_;  // owned, one per config
    Index* storage_ = nullptr;        // shared flat storage, owned
    BuildStats build_stats_;
    bool built_ = false;

    /// Dispatch to the nsg_build_queue_based free function.
    void dispatch_build(
            idx_t n,
            const float* x,
            int num_threads);
};

} // namespace faiss
