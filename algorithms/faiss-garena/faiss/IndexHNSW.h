/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// -*- c++ -*-

#pragma once

#include <vector>

#include <faiss/IndexFlat.h>
#include <faiss/IndexPQ.h>
#include <faiss/IndexScalarQuantizer.h>
#include <faiss/impl/HNSW.h>
#include <faiss/impl/AdaEF.h>
#include <faiss/utils/utils.h>
#include <faiss/impl/ParallelBuildOptions.h>

namespace faiss {

struct IndexHNSW;

/** The HNSW index is a normal random-access index with a HNSW
 * link structure built on top */

struct IndexHNSW : Index {
    typedef HNSW::storage_idx_t storage_idx_t;

    // the link structure
    HNSW hnsw;

    // the sequential storage
    bool own_fields = false;
    Index* storage = nullptr;

    // When set to false, level 0 in the knn graph is not initialized.
    // This option is used by GpuIndexCagra::copyTo(IndexHNSWCagra*)
    // as level 0 knn graph is copied over from the index built by
    // GpuIndexCagra.
    bool init_level0 = true;

    // When set to true, all neighbors in level 0 are filled up
    // to the maximum size allowed (2 * M). This option is used by
    // IndexHHNSWCagra to create a full base layer graph that is
    // used when GpuIndexCagra::copyFrom(IndexHNSWCagra*) is invoked.
    bool keep_max_size_level0 = false;

    void set_ada_ef_model(std::shared_ptr<AdaEFModel> model);
    void clear_ada_ef_model();
    std::shared_ptr<AdaEFModel> get_ada_ef_model() const;
    AdaEFTimingStats get_ada_ef_timing() const;
    void reset_ada_ef_timing() const;

    AdaEFOfflineStats analyze_ada_ef(
            const float* queries,
            idx_t nq,
            const idx_t* ground_truth,
            idx_t ground_truth_k,
            int result_k,
            float target_recall,
            const AdaEFOfflineParameters& parameters = {});

    explicit IndexHNSW(int d = 0, int M = 32, MetricType metric = METRIC_L2);
    explicit IndexHNSW(Index* storage, int M = 32);

    ~IndexHNSW() override;

    void add(idx_t n, const float* x) override;

    /// Trains the storage if needed
    void train(idx_t n, const float* x) override;

    /// entry point for search
    void search(
            idx_t n,
            const float* x,
            idx_t k,
            float* distances,
            idx_t* labels,
            const SearchParameters* params = nullptr) const override;

    void range_search(
            idx_t n,
            const float* x,
            float radius,
            RangeSearchResult* result,
            const SearchParameters* params = nullptr) const override;

    void reconstruct(idx_t key, float* recons) const override;

    void reset() override;

    void shrink_level_0_neighbors(int size);

    /** Perform search only on level 0, given the starting points for
     * each vertex.
     *
     * @param search_type 1:perform one search per nprobe, 2: enqueue
     *                    all entry points
     */
    void search_level_0(
            idx_t n,
            const float* x,
            idx_t k,
            const storage_idx_t* nearest,
            const float* nearest_d,
            float* distances,
            idx_t* labels,
            int nprobe = 1,
            int search_type = 1,
            const SearchParameters* params = nullptr) const;

    /// alternative graph building
    void init_level_0_from_knngraph(int k, const float* D, const idx_t* I);

    /// alternative graph building
    void init_level_0_from_entry_points(
            int npt,
            const storage_idx_t* points,
            const storage_idx_t* nearests);

    // reorder links from nearest to farthest
    void reorder_links();

    void link_singletons();

    void permute_entries(const idx_t* perm);

    DistanceComputer* get_distance_computer() const override;
};

/** Flat index topped with with a HNSW structure to access elements
 *  more efficiently.
 */

struct IndexHNSWFlat : IndexHNSW {
    IndexHNSWFlat();
    IndexHNSWFlat(int d, int M, MetricType metric = METRIC_L2);
};

/** PQ index topped with with a HNSW structure to access elements
 *  more efficiently.
 */
struct IndexHNSWPQ : IndexHNSW {
    IndexHNSWPQ();
    IndexHNSWPQ(
            int d,
            int pq_m,
            int M,
            int pq_nbits = 8,
            MetricType metric = METRIC_L2);
    void train(idx_t n, const float* x) override;
};

/** SQ index topped with a HNSW structure to access elements
 *  more efficiently.
 */
struct IndexHNSWSQ : IndexHNSW {
    IndexHNSWSQ();
    IndexHNSWSQ(
            int d,
            ScalarQuantizer::QuantizerType qtype,
            int M,
            MetricType metric = METRIC_L2);
};

/** 2-level code structure with fast random access
 */
struct IndexHNSW2Level : IndexHNSW {
    IndexHNSW2Level();
    IndexHNSW2Level(Index* quantizer, size_t nlist, int m_pq, int M);

    void flip_to_ivf();

    /// entry point for search
    void search(
            idx_t n,
            const float* x,
            idx_t k,
            float* distances,
            idx_t* labels,
            const SearchParameters* params = nullptr) const override;
};

struct IndexHNSWCagra : IndexHNSW {
    IndexHNSWCagra();
    IndexHNSWCagra(int d, int M, MetricType metric = METRIC_L2);

    /// When set to true, the index is immutable.
    /// This option is used to copy the knn graph from GpuIndexCagra
    /// to the base level of IndexHNSWCagra without adding upper levels.
    /// Doing so enables to search the HNSW index, but removes the
    /// ability to add vectors.
    bool base_level_only = false;

    /// When `base_level_only` is set to `True`, the search function
    /// searches only the base level knn graph of the HNSW index.
    /// This parameter selects the entry point by randomly selecting
    /// some points and using the best one.
    int num_base_level_search_entrypoints = 32;

    void add(idx_t n, const float* x) override;

    /// entry point for search
    void search(
            idx_t n,
            const float* x,
            idx_t k,
            float* distances,
            idx_t* labels,
            const SearchParameters* params = nullptr) const override;
};

void hnsw_add_vertices(
        IndexHNSW& index_hnsw,
        size_t n0,
        size_t n,
        const float* x,
        bool verbose,
        bool preset_levels = false,
        double max_progress = 100.0);

// Allocate locks and levels once, then insert vectors in batches.
// Initialize locks and VisitedTable once even when batch_size is positive.
// Repeated calls to hnsw_add_vertices would incur quadratic lock initialization cost.
// A nonpositive batch_size builds the whole index in one pass, as in hnsw_add_vertices.
void hnsw_add_vertices_batched(
        IndexHNSW& index_hnsw,
        size_t n0,
        size_t n,
        const float* x,
        bool verbose,
        int batch_size = 0,
        double max_progress = 100.0);

void hnsw_add_vertices_privateCache_based(        std::vector<IndexHNSW*>& indexes,        size_t n0,        size_t n,        const float* x,        bool verbose,        int num_threads,        size_t cache_capacity,        bool analysis_mode = false,        double max_progress = 100.0,        bool enable_stats = true,        faiss::BuildStats* out_stats = nullptr);
void hnsw_add_vertices_queue_based(        std::vector<IndexHNSW*>& indexes,        size_t n0,        size_t n,        const float* x,        bool verbose,        int num_threads,        size_t cache_capacity,        size_t scheduler_window = 100,        bool analysis_mode = false,        bool enable_stats = true,        double max_progress = 100.0,        const std::string& hit_ratio_log_path = "",        double hit_ratio_interval = 0.0,        faiss::BuildStats* out_stats = nullptr,        bool fig13_march = false);
// Queue-based method without cache: producer and consumer both compute distances independently
// This is for controlled experiments to measure the overhead/benefit of the queue model itself
void hnsw_add_vertices_queue_no_cache(        std::vector<IndexHNSW*>& indexes,        size_t n0,        size_t n,        const float* x,        bool verbose,        int num_threads,        bool analysis_mode = false,        bool enable_stats = true,        double max_progress = 100.0,        faiss::BuildStats* out_stats = nullptr);
// hnsw_add_vertices_queue_based_optimized is deprecated.
// Use hnsw_add_vertices_queue_based instead.

// Global cache mode: configs built sequentially with a persistent global cache
// (never evicted). Used as a "theoretical upper bound" baseline for cache hit ratio.
void hnsw_add_vertices_global_cache(        std::vector<IndexHNSW*>& indexes,        size_t n0,        size_t n,        const float* x,        bool verbose,        int num_threads,        bool enable_stats = true,        double max_progress = 100.0,        const std::string& hit_ratio_log_path = "",        double hit_ratio_interval = 0.0,        faiss::BuildStats* out_stats = nullptr);
// Shared cache mode: all configs built in parallel, all read+write a shared
// distance cache protected by per-vector shared_mutex. Demonstrates contention
// cost of multi-reader/multi-writer vs zero-contention (queue mode).
void hnsw_add_vertices_shared_cache(        std::vector<IndexHNSW*>& indexes,        size_t n0,        size_t n,        const float* x,        bool verbose,        int num_threads,        bool analysis_mode = false,        bool enable_stats = true,        double max_progress = 100.0,        faiss::BuildStats* out_stats = nullptr,        bool fig13_march = false);
} // namespace faiss
