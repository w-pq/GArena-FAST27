#pragma once

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "../driver/runner.h"
#include "parallel_vamana_builder.h"
#include "pq_graph.h"

namespace garena::vamana {

using driver::Config;
using driver::Matrix;
using driver::Options;
using driver::Target;

inline uint32_t initial_search_l(const Options& options) {
    const auto targets = driver::parse_targets(
            options.targets, options.recall_at, options.target_recall, options.targets_provided);
    uint32_t search_l = 0;
    for (const auto& target : targets) search_l = std::max(search_l, target.result_k);
    return search_l;
}

class ScopedCoutToCerr {
   public:
    ScopedCoutToCerr() : _original(std::cout.rdbuf(std::cerr.rdbuf())) {}
    ~ScopedCoutToCerr() { std::cout.rdbuf(_original); }

    ScopedCoutToCerr(const ScopedCoutToCerr&) = delete;
    ScopedCoutToCerr& operator=(const ScopedCoutToCerr&) = delete;

   private:
    std::streambuf* _original;
};

struct Common {
    using Label = int64_t;
    static constexpr bool is_nsg = false;
    static constexpr bool split_build_stats = true;
    static const char* name() { return "Vamana"; }
    static const char* degree_name() { return "R"; }
    static const char* beam_name() { return "L"; }
    static int search_lower_bound(const Target& target) {
        return static_cast<int>(target.result_k);
    }
    static Matrix load_base(const Options& options) {
        uint64_t rows = 0;
        uint64_t dim = 0;
        diskann::get_bin_metadata(options.data_path, rows, dim);
        if (rows == 0 || dim == 0 || rows > std::numeric_limits<uint32_t>::max() ||
                dim > std::numeric_limits<uint32_t>::max())
            throw std::runtime_error("invalid base matrix dimensions");
        Matrix base;
        base.rows = static_cast<uint32_t>(rows);
        base.dim = static_cast<uint32_t>(dim);
        return base;
    }
    static size_t producer_index(const std::vector<Config>& configs) {
        const auto key = [](const Config& config) {
            const uint64_t effective_degree =
                    static_cast<uint64_t>(std::min(config.degree, config.build_beam));
            const uint64_t workload = static_cast<uint64_t>(config.build_beam) * effective_degree;
            return std::make_tuple(workload, config.build_beam, effective_degree, config.degree);
        };
        return static_cast<size_t>(
                std::max_element(configs.begin(),
                        configs.end(),
                        [&](const Config& a, const Config& b) { return key(a) < key(b); }) -
                configs.begin());
    }
};

class ParallelIndex {
   public:
    template <typename T>
    ParallelIndex(std::shared_ptr<PreparedPqData<T>> prepared,
            std::unique_ptr<diskann::ParallelVamanaBuilder<T>> builder)
        : _implementation(
                  std::make_unique<Implementation<T>>(std::move(prepared), std::move(builder))) {}

    void search(size_t config_index,
            int parameter,
            const float* query,
            uint32_t dim,
            uint32_t offset,
            uint32_t count,
            uint32_t k,
            float* distances,
            Common::Label* labels) {
        _implementation->search(
                config_index, parameter, query, dim, offset, count, k, distances, labels);
    }

   private:
    struct Interface {
        virtual ~Interface() = default;
        virtual void search(size_t config_index,
                int parameter,
                const float* query,
                uint32_t dim,
                uint32_t offset,
                uint32_t count,
                uint32_t k,
                float* distances,
                Common::Label* labels) = 0;
    };

    template <typename T>
    class Implementation final : public Interface {
       public:
        Implementation(std::shared_ptr<PreparedPqData<T>> prepared,
                std::unique_ptr<diskann::ParallelVamanaBuilder<T>> builder)
            : _prepared(std::move(prepared)), _builder(std::move(builder)) {}

        void search(size_t config_index,
                int parameter,
                const float* query,
                uint32_t dim,
                uint32_t offset,
                uint32_t count,
                uint32_t k,
                float* distances,
                Common::Label* labels) override {
#pragma omp parallel for schedule(dynamic, 1)
            for (int64_t local = 0; local < static_cast<int64_t>(count); ++local) {
                const size_t query_index = offset + static_cast<size_t>(local);
                std::vector<uint32_t> ids(k);
                const float* source = query + query_index * dim;
                if constexpr (std::is_same_v<T, float>) {
                    _builder->search(config_index,
                            source,
                            k,
                            static_cast<uint32_t>(parameter),
                            ids.data(),
                            distances + query_index * k);
                } else {
                    std::vector<T> converted(dim);
                    std::transform(source, source + dim, converted.begin(), [](float value) {
                        return static_cast<T>(value);
                    });
                    _builder->search(config_index,
                            converted.data(),
                            k,
                            static_cast<uint32_t>(parameter),
                            ids.data(),
                            distances + query_index * k);
                }
                for (uint32_t j = 0; j < k; ++j)
                    labels[query_index * k + j] = static_cast<Common::Label>(ids[j]);
            }
        }

       private:
        std::shared_ptr<PreparedPqData<T>> _prepared;
        std::unique_ptr<diskann::ParallelVamanaBuilder<T>> _builder;
    };

    std::unique_ptr<Interface> _implementation;
};

struct GraphBuild {
    std::unique_ptr<ParallelIndex> index;
    diskann::ParallelBuildResult stats;
};

template <typename T>
GraphBuild build_graph(std::shared_ptr<PreparedPqData<T>> prepared,
        const std::vector<Config>& configs,
        const Options& options,
        size_t cache_capacity) {
    std::vector<diskann::VamanaConfig> native_configs;
    native_configs.reserve(configs.size());
    for (const auto& config : configs)
        native_configs.emplace_back(static_cast<uint32_t>(config.degree),
                static_cast<uint32_t>(config.build_beam),
                kGraphAlpha);
    auto builder = std::make_unique<diskann::ParallelVamanaBuilder<T>>(prepared->data_store,
            prepared->pq_store,
            prepared->rows,
            prepared->dim,
            prepared->pq_chunks,
            diskann::Metric::L2,
            native_configs,
            static_cast<uint32_t>(options.build_threads),
            cache_capacity,
            initial_search_l(options),
            options.query_path.empty() ? 0 : static_cast<uint32_t>(options.query_threads));
    const auto result = builder->build();
    if (!result.success) throw std::runtime_error("PQ graph build failed");
    return {std::make_unique<ParallelIndex>(std::move(prepared), std::move(builder)), result};
}

template <typename T>
std::shared_ptr<PreparedPqData<T>> serial_prepared_data(const Options& options) {
    static std::string cached_path;
    static std::shared_ptr<PreparedPqData<T>> cached;
    if (!cached || cached_path != options.data_path) {
        cached = prepare_pq_data<T>(options.data_path);
        cached_path = options.data_path;
    }
    return cached;
}

template <typename Function>
auto dispatch_data_type(const Options& options, Function&& function) {
    struct FloatTag {
        using type = float;
    };
    struct Uint8Tag {
        using type = uint8_t;
    };
    struct Int8Tag {
        using type = int8_t;
    };
    if (options.data_type == "float") return function(FloatTag{});
    if (options.data_type == "uint8") return function(Uint8Tag{});
    if (options.data_type == "int8") return function(Int8Tag{});
    throw std::runtime_error("unsupported data_type '" + options.data_type + "'");
}

struct SerialAdapter : Common {
    using Index = ParallelIndex;

    struct Built {
        std::unique_ptr<Index> index;
        double seconds;
    };

    static Built build_serial(const Matrix&, const Config& config, const Options& options) {
        ScopedCoutToCerr redirect;
        return dispatch_data_type(options, [&](auto tag) {
            using T = typename decltype(tag)::type;
            auto prepared = serial_prepared_data<T>(options);
            auto built = build_graph<T>(prepared, {config}, options, 0);
            return Built{std::move(built.index),
                    prepared->prepare_seconds + built.stats.total_build_time_s};
        });
    }

    static void search(Index& index,
            size_t config_index,
            int parameter,
            const float* query,
            uint32_t dim,
            uint32_t offset,
            uint32_t count,
            uint32_t k,
            float* distances,
            Label* labels) {
        index.search(config_index, parameter, query, dim, offset, count, k, distances, labels);
    }

    static void save(Index&, const Config&, const std::string&) {
        // GArena benchmark artifacts are intentionally temporary.
    }
};

struct ParallelAdapter : Common {
    using Index = ParallelIndex;

    struct Built {
        std::unique_ptr<Index> index;
        driver::BuildStats stats;
    };

    static Built build_parallel(
            const Matrix&, const std::vector<Config>& configs, const Options& options) {
        ScopedCoutToCerr redirect;
        return dispatch_data_type(options, [&](auto tag) {
            using T = typename decltype(tag)::type;
            auto prepared = prepare_pq_data<T>(options.data_path);
            auto built = build_graph<T>(prepared, configs, options, options.cache_capacity);
            const double pq_prepare_seconds = prepared->prepare_seconds;
            const double graph_build_seconds = built.stats.total_build_time_s;
            return Built{std::move(built.index),
                    {pq_prepare_seconds + graph_build_seconds,
                            built.stats.cache_hit_ratio,
                            built.stats.total_cache_hits,
                            built.stats.total_cache_queries,
                            pq_prepare_seconds,
                            graph_build_seconds}};
        });
    }

    static void search(Index& index,
            size_t config_index,
            int parameter,
            const float* query,
            uint32_t dim,
            uint32_t offset,
            uint32_t count,
            uint32_t k,
            float* distances,
            Label* labels) {
        index.search(config_index, parameter, query, dim, offset, count, k, distances, labels);
    }
};

}  // namespace garena::vamana
