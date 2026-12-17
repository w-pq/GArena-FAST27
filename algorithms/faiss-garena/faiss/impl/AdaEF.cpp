/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <faiss/impl/AdaEF.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace faiss {

namespace {

constexpr char MAGIC[] = "FAISS_ADA_EF_V1";
constexpr float SCORE_Z[] = {
        -3.090232306f,
        -2.878161739f,
        -2.747781386f,
        -2.652069808f,
        -2.575829304f};

template <typename T>
void write_value(std::ofstream& output, const T& value) {
    output.write(reinterpret_cast<const char*>(&value), sizeof(T));
    if (!output) {
        throw std::runtime_error("failed to write Ada-EF model");
    }
}

template <typename T>
void read_value(std::ifstream& input, T& value) {
    input.read(reinterpret_cast<char*>(&value), sizeof(T));
    if (!input) {
        throw std::runtime_error("truncated Ada-EF model");
    }
}

} // namespace

float AdaEFModel::score(
        const float* query,
        const float* distances,
        size_t count) const {
    if (!query || !distances || !count || dimension <= 0 ||
        moments.size() != static_cast<size_t>(dimension) * 4) {
        return 0.0f;
    }

    double mean = 0.0;
    double variance = 0.0;
    for (int i = 0; i < dimension; ++i) {
        const double q = query[i];
        const double m1 = moments[static_cast<size_t>(i) * 4];
        const double m2 = moments[static_cast<size_t>(i) * 4 + 1];
        const double m3 = moments[static_cast<size_t>(i) * 4 + 2];
        const double m4 = moments[static_cast<size_t>(i) * 4 + 3];
        const double component_mean = m2 - 2.0 * q * m1 + q * q;
        const double component_second = m4 - 4.0 * q * m3 + 6.0 * q * q * m2 -
                4.0 * q * q * q * m1 + q * q * q * q;
        mean += component_mean;
        variance += std::max(
                0.0, component_second - component_mean * component_mean);
    }

    const float standard_deviation =
            static_cast<float>(std::sqrt(std::max(0.0, variance)));
    int counts[5] = {};
    for (size_t i = 0; i < count; ++i) {
        const float distance = distances[i];
        for (int bin = 0; bin < 5; ++bin) {
            if (distance <
                static_cast<float>(mean) + SCORE_Z[bin] * standard_deviation) {
                counts[bin]++;
                break;
            }
        }
    }

    constexpr float weights[] = {
            100.0f,
            100.0f * 0.367879441f,
            100.0f * 0.135335283f,
            100.0f * 0.049787068f,
            100.0f * 0.018315639f};
    float result = 0.0f;
    for (int bin = 0; bin < 5; ++bin) {
        result += static_cast<float>(counts[bin]) / static_cast<float>(count) *
                weights[bin];
    }
    return std::clamp(result, 0.0f, 100.0f);
}

int AdaEFModel::estimate_ef(float score_value) const {
    if (max_ef <= 0) {
        return std::max(1, initial_ef);
    }
    const int center = std::clamp(static_cast<int>(score_value), 0, 100);
    int first = ef_by_score[center];
    if (center > 0 && center < 100) {
        first = (ef_by_score[center - 1] + first + ef_by_score[center + 1]) / 3;
    }
    return std::clamp(std::max(first, initial_ef), 1, max_ef);
}

size_t AdaEFModel::search_capacity() const {
    return static_cast<size_t>(std::max({1, max_ef, initial_ef})) +
            statistics_count;
}

void AdaEFModel::reset_timing() const {
    tuning_ns.store(0, std::memory_order_relaxed);
    tuning_queries.store(0, std::memory_order_relaxed);
    selected_ef_sum.store(0, std::memory_order_relaxed);
}

AdaEFTimingStats AdaEFModel::timing() const {
    return {tuning_ns.load(std::memory_order_relaxed),
            tuning_queries.load(std::memory_order_relaxed),
            selected_ef_sum.load(std::memory_order_relaxed)};
}

void AdaEFModel::record_tuning(uint64_t elapsed_ns, int ef) const {
    tuning_ns.fetch_add(elapsed_ns, std::memory_order_relaxed);
    tuning_queries.fetch_add(1, std::memory_order_relaxed);
    selected_ef_sum.fetch_add(
            static_cast<uint64_t>(std::max(0, ef)), std::memory_order_relaxed);
}

void AdaEFModel::save(const std::string& path) const {
    std::ofstream output(path, std::ios::binary);
    if (!output) {
        throw std::runtime_error(
                "cannot open Ada-EF model for writing: " + path);
    }
    const uint32_t magic_size = sizeof(MAGIC);
    write_value(output, magic_size);
    output.write(MAGIC, magic_size);
    write_value(output, dimension);
    write_value(output, statistics_count);
    write_value(output, initial_ef);
    write_value(output, max_ef);
    write_value(output, result_k);
    write_value(output, target_recall);
    const uint64_t moment_count = moments.size();
    write_value(output, moment_count);
    if (moment_count) {
        output.write(
                reinterpret_cast<const char*>(moments.data()),
                sizeof(double) * moment_count);
    }
    output.write(
            reinterpret_cast<const char*>(ef_by_score.data()),
            sizeof(ef_by_score));
    if (!output) {
        throw std::runtime_error("failed to write Ada-EF model: " + path);
    }
}

std::shared_ptr<AdaEFModel> AdaEFModel::load(const std::string& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error(
                "cannot open Ada-EF model for reading: " + path);
    }
    uint32_t magic_size = 0;
    read_value(input, magic_size);
    if (magic_size != sizeof(MAGIC)) {
        throw std::runtime_error("invalid Ada-EF model header");
    }
    std::string magic(magic_size, '\0');
    input.read(magic.data(), magic_size);
    if (!input || std::memcmp(magic.data(), MAGIC, magic_size) != 0) {
        throw std::runtime_error("invalid Ada-EF model header");
    }

    auto model = std::make_shared<AdaEFModel>();
    read_value(input, model->dimension);
    read_value(input, model->statistics_count);
    read_value(input, model->initial_ef);
    read_value(input, model->max_ef);
    read_value(input, model->result_k);
    read_value(input, model->target_recall);
    if (model->dimension <= 0 || model->statistics_count == 0 ||
        model->max_ef <= 0) {
        throw std::runtime_error("invalid Ada-EF model contents");
    }
    uint64_t moment_count = 0;
    read_value(input, moment_count);
    if (moment_count > static_cast<uint64_t>(model->dimension) * 4) {
        throw std::runtime_error("invalid Ada-EF moment count");
    }
    model->moments.resize(static_cast<size_t>(moment_count));
    if (moment_count) {
        input.read(
                reinterpret_cast<char*>(model->moments.data()),
                sizeof(double) * moment_count);
    }
    input.read(
            reinterpret_cast<char*>(model->ef_by_score.data()),
            sizeof(model->ef_by_score));
    if (!input ||
        model->moments.size() != static_cast<size_t>(model->dimension) * 4) {
        throw std::runtime_error("invalid Ada-EF model contents");
    }
    return model;
}

AdaEFSearchState::AdaEFSearchState(
        const AdaEFModel* model_value,
        const float* query_value,
        float* score_output_value,
        int* ef_output_value,
        int forced_ef_value,
        bool record_timing_value)
        : model(model_value),
          query(query_value),
          score_output(score_output_value),
          ef_output(ef_output_value),
          forced_ef(forced_ef_value),
          record_timing(record_timing_value) {
    if (!model || !query) {
        throw std::invalid_argument("Ada-EF search requires a model and query");
    }
    distances.reserve(model->statistics_count);
    selected_ef = model->initial_ef;
}

void AdaEFSearchState::observe(float distance) {
    if (selected || distances.size() >= model->statistics_count) {
        return;
    }
    distances.push_back(distance);
    if (distances.size() == model->statistics_count) {
        finalize();
    }
}

void AdaEFSearchState::finalize() {
    if (selected || distances.empty()) {
        return;
    }
    const auto begin = std::chrono::steady_clock::now();
    score_value = model->score(query, distances.data(), distances.size());
    selected_ef = forced_ef > 0 ? forced_ef : model->estimate_ef(score_value);
    const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                 std::chrono::steady_clock::now() - begin)
                                 .count();
    if (record_timing) {
        model->record_tuning(
                static_cast<uint64_t>(std::max<int64_t>(0, elapsed)),
                selected_ef);
    }
    selected = true;
    if (score_output) {
        *score_output = score_value;
    }
    if (ef_output) {
        *ef_output = selected_ef;
    }
}

} // namespace faiss
