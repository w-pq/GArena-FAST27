/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <faiss/IndexNSGParallel.h>

#include <omp.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <stdexcept>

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

IndexNSGParallel::IndexNSGParallel(int d, MetricType metric)
        : Index(d, metric) {}

IndexNSGParallel::~IndexNSGParallel() {
    reset();
}

// ---------------------------------------------------------------
// Configuration management
// ---------------------------------------------------------------

void IndexNSGParallel::add_config(const Config& config) {
    FAISS_THROW_IF_NOT_MSG(
            !built_, "Cannot add configs after build. Call reset() first.");
    FAISS_THROW_IF_NOT_MSG(config.R > 0, "Config.R must be > 0");
    FAISS_THROW_IF_NOT_MSG(config.L > 0, "Config.L must be > 0");
    configs_.push_back(config);
}

void IndexNSGParallel::add_configs(const std::vector<Config>& configs) {
    for (const auto& c : configs) {
        add_config(c);
    }
}

void IndexNSGParallel::clear_configs() {
    FAISS_THROW_IF_NOT_MSG(
            !built_,
            "Cannot clear configs after build. Call reset() first.");
    configs_.clear();
}

const IndexNSGParallel::Config& IndexNSGParallel::get_config(size_t i) const {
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

void IndexNSGParallel::add(idx_t n, const float* x) {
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

    // 2. Create per-config IndexNSG instances sharing this storage
    indexes_.resize(configs_.size(), nullptr);
    for (size_t i = 0; i < configs_.size(); i++) {
        const auto& cfg = configs_[i];
        auto* idx = new IndexNSG(storage_, cfg.R);
        idx->nsg.L = cfg.L;
        idx->own_fields = false; // don't own storage (we own it)
        idx->GK = build_options.gk;
        idx->nndescent_S = build_options.nndescent_s;
        idx->nndescent_R = build_options.nndescent_r;
        idx->nndescent_L = (build_options.nndescent_l > 0)
                ? build_options.nndescent_l
                : (build_options.gk + 50);
        idx->nndescent_iter = build_options.nndescent_iter;
        indexes_[i] = idx;
    }

    // 3. Determine effective thread count
    int num_threads = build_options.num_threads;
    if (num_threads <= 0) {
        num_threads = omp_get_max_threads();
    }

    // 4. Build
    double t0 = get_time_ms();
    dispatch_build(n, x, num_threads);
    double t1 = get_time_ms();

    build_stats_.total_build_time_ms = t1 - t0;
    ntotal = n;
    built_ = true;

    // Ensure each individual IndexNSG has ntotal set (needed for search)
    for (auto* idx : indexes_) {
        if (idx) {
            idx->ntotal = n;
        }
    }
}

void IndexNSGParallel::train(idx_t /*n*/, const float* /*x*/) {
    // No training needed for flat storage
}

// ---------------------------------------------------------------
// Index interface: search
// ---------------------------------------------------------------

void IndexNSGParallel::search(
        idx_t n,
        const float* x,
        idx_t k,
        float* distances,
        idx_t* labels,
        const SearchParameters* params) const {
    FAISS_THROW_IF_NOT_MSG(built_, "Index not built yet. Call add() first.");

    // Determine which config to search and search_L
    int config_idx = 0;
    int search_L = -1; // -1 means use default (max(nsg.search_L, k))

    if (params) {
        auto* p = dynamic_cast<const SearchParametersNSGParallel*>(params);
        if (p) {
            config_idx = p->config_index;
            search_L = p->search_L;
        }
    }

    FAISS_THROW_IF_NOT_FMT(
            config_idx >= 0 && (size_t)config_idx < indexes_.size(),
            "config_index %d out of range [0, %zu)",
            config_idx,
            indexes_.size());

    IndexNSG* idx = const_cast<IndexNSG*>(indexes_[config_idx]);
    FAISS_THROW_IF_NOT_MSG(
            idx != nullptr,
            "Index at config_index has been extracted. Cannot search.");

    // IndexNSG::search does not accept SearchParameters (throws if non-null).
    // Instead, set search_L on the NSG struct directly before searching.
    int saved_search_L = idx->nsg.search_L;
    if (search_L > 0) {
        idx->nsg.search_L = search_L;
    }
    idx->search(n, x, k, distances, labels, nullptr);
    idx->nsg.search_L = saved_search_L;
}

// ---------------------------------------------------------------
// Index interface: reset
// ---------------------------------------------------------------

void IndexNSGParallel::reset() {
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

const IndexNSG* IndexNSGParallel::get_index(size_t config_idx) const {
    FAISS_THROW_IF_NOT_FMT(
            config_idx < indexes_.size(),
            "config_index %zu out of range [0, %zu)",
            config_idx,
            indexes_.size());
    return indexes_[config_idx];
}

IndexNSG* IndexNSGParallel::get_index(size_t config_idx) {
    FAISS_THROW_IF_NOT_FMT(
            config_idx < indexes_.size(),
            "config_index %zu out of range [0, %zu)",
            config_idx,
            indexes_.size());
    return indexes_[config_idx];
}

IndexNSG* IndexNSGParallel::extract_index(size_t config_idx) {
    FAISS_THROW_IF_NOT_MSG(built_, "Index not built yet.");
    FAISS_THROW_IF_NOT_FMT(
            config_idx < indexes_.size(),
            "config_index %zu out of range [0, %zu)",
            config_idx,
            indexes_.size());
    FAISS_THROW_IF_NOT_MSG(
            indexes_[config_idx] != nullptr,
            "Index already extracted at this config_index.");

    IndexNSG* idx = indexes_[config_idx];

    // Clone the storage so the extracted index is self-contained
    Index* cloned_storage = clone_index(storage_);
    idx->storage = cloned_storage;
    idx->own_fields = true; // now owns its storage

    indexes_[config_idx] = nullptr;
    return idx;
}

// ---------------------------------------------------------------
// Private: dispatch to nsg_build_queue_based
// ---------------------------------------------------------------

void IndexNSGParallel::dispatch_build(
        idx_t n,
        const float* x,
        int num_threads) {
    std::vector<IndexNSG*> ptrs(indexes_.begin(), indexes_.end());

    // Match HNSW producer selection: prefer the largest graph degree,
    // then the largest construction-search width.
    size_t best_idx = 0;
    int best_R = configs_[0].R;
    int best_L = configs_[0].L;
    for (size_t i = 1; i < configs_.size(); i++) {
        if (configs_[i].R > best_R ||
            (configs_[i].R == best_R && configs_[i].L > best_L)) {
            best_R = configs_[i].R;
            best_L = configs_[i].L;
            best_idx = i;
        }
    }
    if (best_idx != 0) {
        std::swap(ptrs[0], ptrs[best_idx]);
    }

    nsg_build_queue_based(
            ptrs,
            storage_,
            n,
            x,
            build_options.verbose,
            num_threads,
            build_options.cache_capacity,
            build_options.enable_stats,
            build_options.max_progress,
            build_options.use_cache,
            build_options.gk,
            build_options.nndescent_s,
            build_options.nndescent_r,
            build_options.nndescent_l,
            build_options.nndescent_iter,
            &build_stats_.total_cache_hits,
            &build_stats_.total_cache_queries);
    build_stats_.cache_hit_ratio = build_stats_.total_cache_queries
            ? static_cast<double>(build_stats_.total_cache_hits) /
                    build_stats_.total_cache_queries
            : 0.0;
}

} // namespace faiss
