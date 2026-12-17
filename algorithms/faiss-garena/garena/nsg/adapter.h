#pragma once

#include "../driver/runner.h"

#include <faiss/IndexNSG.h>
#include <faiss/IndexNSGParallel.h>

#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <vector>

namespace garena::nsg {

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
            throw std::runtime_error("cannot redirect NSG library stdout");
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
    static constexpr bool is_nsg = true;
    static const char* name() { return "NSG"; }
    static const char* degree_name() { return "R"; }
    static const char* beam_name() { return "L"; }
    static int search_lower_bound(const Target& target) {
        return static_cast<int>(target.result_k);
    }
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
    using Index = faiss::IndexNSGFlat;
    struct Built {
        std::unique_ptr<Index> index;
        double seconds;
    };

    static Built build_serial(const Matrix& base, const Config& config, const Options&) {
        const auto begin = std::chrono::steady_clock::now();
        auto index = std::make_unique<Index>(base.dim, config.degree, faiss::METRIC_L2);
        index->nsg.L = config.build_beam;
        {
            StdoutToStderr redirect;
            index->add(base.rows, base.values.data());
        }
        return {std::move(index), std::chrono::duration<double>(
                                          std::chrono::steady_clock::now() - begin).count()};
    }

    static void search(Index& index, size_t, int parameter, const float* query, uint32_t dim,
                       uint32_t offset, uint32_t count, uint32_t k, float* distances,
                       Label* labels, bool = false) {
        index.nsg.search_L = parameter;
        index.search(count, query + static_cast<size_t>(offset) * dim, k,
                     distances + static_cast<size_t>(offset) * k,
                     labels + static_cast<size_t>(offset) * k);
    }

    static void save(Index&, const Config&, const std::string&) {}
    static void prepare_ada_ef(
            Index&, const Matrix&, const Matrix&, const driver::GroundTruth&, const Target&,
            const Options&) {}
    static int ada_ef_initial_ef(const Index&) { return 1; }
    static driver::AdaEFMeasurement ada_ef_measurement(const Index&) { return {}; }
};

struct ParallelAdapter : Common {
    using Index = faiss::IndexNSGParallel;
    struct Built {
        std::unique_ptr<Index> index;
        driver::BuildStats stats;
    };

    static Built build_parallel(
            const Matrix& base, const std::vector<Config>& configs, const Options& options) {
        auto index = std::make_unique<Index>(base.dim, faiss::METRIC_L2);
        for (const auto& config : configs)
            index->add_config({config.degree, config.build_beam});
        index->build_options.num_threads = options.build_threads;
        index->build_options.cache_capacity = options.cache_capacity;
        index->build_options.verbose = false;
        {
            StdoutToStderr redirect;
            index->add(base.rows, base.values.data());
        }
        const auto& source = index->get_build_stats();
        return {std::move(index),
                {source.total_build_time_ms / 1000.0, source.cache_hit_ratio,
                 source.total_cache_hits, source.total_cache_queries}};
    }

    static void search(Index& index, size_t config_index, int parameter, const float* query,
                       uint32_t dim, uint32_t offset, uint32_t count, uint32_t k,
                       float* distances, Label* labels, bool = false) {
        faiss::SearchParametersNSGParallel params;
        params.config_index = static_cast<int>(config_index);
        params.search_L = parameter;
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

}  // namespace garena::nsg
