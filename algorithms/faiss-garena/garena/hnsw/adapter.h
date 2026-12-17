#pragma once

#include "../driver/runner.h"

#include <faiss/IndexHNSW.h>
#include <faiss/IndexHNSWParallel.h>
#include <faiss/index_io.h>

#include <unistd.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace garena::hnsw {

using driver::Config;
using driver::Matrix;
using driver::Options;
using driver::Target;

class StdoutToStderr {
   public:
    StdoutToStderr() {
        std::fflush(stdout);
        saved_ = dup(STDOUT_FILENO);
        if (saved_ < 0 || dup2(STDERR_FILENO, STDOUT_FILENO) < 0) {
            if (saved_ >= 0) close(saved_);
            throw std::runtime_error("cannot redirect HNSW library stdout");
        }
    }
    ~StdoutToStderr() {
        std::fflush(stdout);
        if (saved_ >= 0) {
            dup2(saved_, STDOUT_FILENO);
            close(saved_);
        }
    }
    StdoutToStderr(const StdoutToStderr&) = delete;
    StdoutToStderr& operator=(const StdoutToStderr&) = delete;

   private:
    int saved_ = -1;
};

struct Common {
    using Label = faiss::idx_t;
    static constexpr bool is_nsg = false;
    static const char* name() { return "HNSW"; }
    static const char* degree_name() { return "M"; }
    static const char* beam_name() { return "EFC"; }
    static int search_lower_bound(const Target&) { return 1; }
    static size_t producer_index(const std::vector<Config>& configs) {
        return static_cast<size_t>(std::max_element(
                configs.begin(), configs.end(), [](const Config& a, const Config& b) {
                    return a.degree < b.degree ||
                            (a.degree == b.degree &&
                             a.build_beam < b.build_beam);
                }) - configs.begin());
    }
};

struct SerialAdapter : Common {
    using Index = faiss::IndexHNSWFlat;
    struct Built {
        std::unique_ptr<Index> index;
        double seconds;
    };

    static Built build_serial(const Matrix& base, const Config& config, const Options& options) {
        const auto begin = std::chrono::steady_clock::now();
        auto index = std::make_unique<Index>(base.dim, config.degree, faiss::METRIC_L2);
        index->hnsw.efConstruction = config.build_beam;
        index->storage->add(base.rows, base.values.data());
        index->ntotal = base.rows;
        int batch_size = static_cast<int>(base.rows * options.batch_ratio);
        if (batch_size <= 0) batch_size = base.rows;
        faiss::hnsw_add_vertices_batched(
                *index, 0, base.rows, base.values.data(), false, batch_size);
        return {std::move(index), std::chrono::duration<double>(
                                          std::chrono::steady_clock::now() - begin).count()};
    }

    static void search(Index& index, size_t, int parameter, const float* query, uint32_t dim,
                       uint32_t offset, uint32_t count, uint32_t k, float* distances,
                       Label* labels, bool ada_ef = false) {
        faiss::SearchParametersHNSW params;
        params.efSearch = parameter;
        params.ada_ef = ada_ef;
        index.search(count, query + static_cast<size_t>(offset) * dim, k,
                     distances + static_cast<size_t>(offset) * k,
                     labels + static_cast<size_t>(offset) * k, &params);
    }

    static void prepare_ada_ef(
            Index& index,
            const Matrix& base,
            const Matrix& query,
            const driver::GroundTruth& ground_truth,
            const Target& target,
            const Options& options) {
        std::shared_ptr<faiss::AdaEFModel> model;
        if (!options.ada_ef_model.empty()) {
            std::ifstream input(options.ada_ef_model, std::ios::binary);
            if (input.good()) {
                model = faiss::AdaEFModel::load(options.ada_ef_model);
            }
        }
        if (!model) {
            std::vector<faiss::idx_t> ids(
                    static_cast<size_t>(ground_truth.rows) * target.gt_scope);
            for (uint32_t row = 0; row < ground_truth.rows; ++row) {
                for (uint32_t column = 0; column < target.gt_scope; ++column) {
                    ids[static_cast<size_t>(row) * target.gt_scope + column] =
                            ground_truth.ids[static_cast<size_t>(row) * ground_truth.k + column];
                }
            }
            faiss::AdaEFOfflineParameters parameters;
            parameters.sample_queries = options.ada_ef_samples;
            parameters.statistics_count = options.ada_ef_statistics;
            parameters.min_ef = options.ada_ef_min_ef;
            parameters.max_ef = options.ada_ef_max_ef;
            const faiss::AdaEFOfflineStats stats = index.analyze_ada_ef(
                    query.values.data(),
                    query.rows,
                    ids.data(),
                    target.gt_scope,
                    static_cast<int>(target.result_k),
                    static_cast<float>(target.recall),
                    parameters);
            std::fprintf(stderr,
                    "[ADA-EF OFFLINE] estimator=%.3fs adaptor=%.3fs samples=%zu "
                    "statistics=%zu ef=[%d,%d]\n",
                    stats.estimator_seconds,
                    stats.adaptor_seconds,
                    stats.sampled_queries,
                    index.get_ada_ef_model()->statistics_count,
                    stats.initial_ef,
                    stats.max_ef);
            model = index.get_ada_ef_model();
            if (!options.ada_ef_model.empty()) {
                model->save(options.ada_ef_model);
            }
        }
        if (model->dimension != static_cast<int>(base.dim) ||
                model->result_k != static_cast<int>(target.result_k) ||
                std::abs(model->target_recall - static_cast<float>(target.recall)) > 1e-6f) {
            throw std::runtime_error(
                    "Ada-EF model does not match dimension, result_k, or target recall");
        }
        index.set_ada_ef_model(std::move(model));
        index.reset_ada_ef_timing();
    }

    static int ada_ef_initial_ef(const Index& index) {
        const auto model = index.get_ada_ef_model();
        return model ? model->initial_ef : 1;
    }

    static driver::AdaEFMeasurement ada_ef_measurement(const Index& index) {
        const auto timing = index.get_ada_ef_timing();
        const double tuning_us = timing.tuning_ns / 1000.0;
        return {tuning_us,
                timing.queries ? tuning_us / timing.queries : 0.0,
                timing.queries ? static_cast<double>(timing.selected_ef_sum) / timing.queries : 0.0};
    }

    static void save(Index& index, const Config& config, const std::string& directory) {
        if (!directory.empty()) {
            const std::string path = directory + "/M" + std::to_string(config.degree) +
                    "_EFC" + std::to_string(config.build_beam) + ".index";
            faiss::write_index(&index, path.c_str());
        }
    }
};

struct ParallelAdapter : Common {
    using Index = faiss::IndexHNSWParallel;
    struct Built {
        std::unique_ptr<Index> index;
        driver::BuildStats stats;
    };

    static Built build_parallel(
            const Matrix& base, const std::vector<Config>& configs, const Options& options) {
        auto index = std::make_unique<Index>(base.dim, faiss::METRIC_L2);
        for (const auto& config : configs)
            index->add_config({config.degree, config.build_beam});
        const bool fig13 = options.method == "fig13_queue" ||
                           options.method == "fig13_shared_cache";
        index->build_options.fig13_march = fig13;
        index->build_options.method = faiss::parse_build_method(
                fig13 ? options.method.substr(6) : options.method);
        index->build_options.num_threads = options.build_threads;
        index->build_options.cache_capacity = options.cache_capacity;
        index->build_options.scheduler_window = options.scheduler_window;
        index->build_options.analysis_mode = options.analysis_mode;
        index->build_options.hit_ratio_log_path = options.hit_ratio_log_path;
        index->build_options.hit_ratio_interval = options.hit_ratio_interval;
        index->build_options.verbose = false;
        {
            StdoutToStderr redirect;
            index->add(base.rows, base.values.data());
        }
        const auto& source = index->get_build_stats();
        return {std::move(index),
                {source.total_build_time_ms / 1000.0, source.cache_hit_ratio,
                 source.total_cache_hits, source.total_cache_queries,
                 source.peak_scheduler_backlog, source.produced_tasks,
                 source.consumed_tasks, source.window_throttles,
                 source.empty_polls, source.worker_idle_time_ms,
                 source.barrier_wait_time_ms, source.peak_cache_count,
                 source.peak_cache_entries, source.distance_compute_time_ms,
                 source.cache_read_time_ms, source.cache_write_time_ms}};
    }

    static void search(Index& index, size_t config_index, int parameter, const float* query,
                       uint32_t dim, uint32_t offset, uint32_t count, uint32_t k,
                       float* distances, Label* labels, bool = false) {
        faiss::SearchParametersHNSWParallel params;
        params.config_index = static_cast<int>(config_index);
        params.efSearch = parameter;
        index.search(count, query + static_cast<size_t>(offset) * dim, k,
                     distances + static_cast<size_t>(offset) * k,
                     labels + static_cast<size_t>(offset) * k, &params);
    }

    static void prepare_ada_ef(
            Index&, const Matrix&, const Matrix&, const driver::GroundTruth&, const Target&,
            const Options&) {}
    static int ada_ef_initial_ef(const Index&) { return 1; }
    static driver::AdaEFMeasurement ada_ef_measurement(const Index&) { return {}; }
};

}  // namespace garena::hnsw
