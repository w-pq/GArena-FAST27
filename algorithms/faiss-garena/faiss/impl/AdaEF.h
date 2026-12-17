/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace faiss {

struct AdaEFOfflineParameters {
    size_t sample_queries = 200;
    size_t statistics_count = 0;
    int min_ef = 1;
    int max_ef = 4096;
};

struct AdaEFOfflineStats {
    double estimator_seconds = 0.0;
    double adaptor_seconds = 0.0;
    size_t sampled_queries = 0;
    int initial_ef = 0;
    int max_ef = 0;
};

struct AdaEFTimingStats {
    uint64_t tuning_ns = 0;
    uint64_t queries = 0;
    uint64_t selected_ef_sum = 0;
};

/** Static Ada-EF estimator and score-to-ef adaptor for an immutable L2 index.
 */
struct AdaEFModel {
    int dimension = 0;
    size_t statistics_count = 0;
    int initial_ef = 0;
    int max_ef = 0;
    int result_k = 0;
    float target_recall = 0.0f;

    // Raw moments are enough for the diagonal/ideal L2 estimator and keep
    // offline analysis O(n*d), instead of materializing a d-by-d covariance.
    std::vector<double> moments;
    std::array<int, 101> ef_by_score{};

    mutable std::atomic<uint64_t> tuning_ns{0};
    mutable std::atomic<uint64_t> tuning_queries{0};
    mutable std::atomic<uint64_t> selected_ef_sum{0};

    float score(const float* query, const float* distances, size_t count) const;
    int estimate_ef(float score) const;
    size_t search_capacity() const;
    void reset_timing() const;
    AdaEFTimingStats timing() const;
    void record_tuning(uint64_t elapsed_ns, int ef) const;

    void save(const std::string& path) const;
    static std::shared_ptr<AdaEFModel> load(const std::string& path);
};

/** Per-query state used only when SearchParametersHNSW::ada_ef is enabled. */
struct AdaEFSearchState {
    const AdaEFModel* model = nullptr;
    const float* query = nullptr;
    float* score_output = nullptr;
    int* ef_output = nullptr;
    std::vector<float> distances;
    bool selected = false;
    float score_value = 0.0f;
    int selected_ef = 0;
    int forced_ef = 0;
    bool record_timing = true;

    AdaEFSearchState(
            const AdaEFModel* model,
            const float* query,
            float* score_output = nullptr,
            int* ef_output = nullptr,
            int forced_ef = 0,
            bool record_timing = true);

    void observe(float distance);
    void finalize();
    bool is_selected() const {
        return selected;
    }
    int ef() const {
        return selected_ef;
    }
};

} // namespace faiss
