#pragma once

#include "common.h"

#include <omp.h>

#include <chrono>
#include <cstdio>
#include <ctime>
#include <exception>
#include <iostream>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>
#include <unistd.h>

namespace garena::driver {

template <typename Adapter, typename = void>
struct HasSplitBuildStats : std::false_type {};

template <typename Adapter>
struct HasSplitBuildStats<Adapter, std::void_t<decltype(Adapter::split_build_stats)>>
    : std::bool_constant<Adapter::split_build_stats> {};

template <typename Adapter, typename Index>
Sample evaluate(Index& index, size_t config_index, int parameter, const Matrix& query,
                const GroundTruth& gt, const Target& target, int query_threads,
                int query_repeats) {
    using Label = typename Adapter::Label;
    std::vector<Label> labels(static_cast<size_t>(query.rows) * target.result_k);
    std::vector<float> distances(labels.size());
    auto search = [&](uint32_t offset, uint32_t count) {
        Adapter::search(index, config_index, parameter, query.values.data(), query.dim,
                        offset, count, target.result_k, distances.data(), labels.data());
    };
    Measurement measurement =
            measure(target.objective, query.rows, static_cast<uint32_t>(query_threads),
                    query_repeats, search);
    return {parameter, recall(gt, labels, target.result_k, target.gt_scope), measurement};
}

template <typename Adapter, typename Index>
Sample tune(Index& index, size_t config_index, const Matrix& query, const GroundTruth& gt,
            const Target& target, const Options& options) {
    auto run = [&](int parameter) {
        return evaluate<Adapter>(
                index, config_index, parameter, query, gt, target, options.query_threads,
                options.query_repeats);
    };
    const int lower = Adapter::search_lower_bound(target);
    if (options.search_parameter > 0) {
        if (options.search_parameter < lower)
            throw std::runtime_error("explicit search parameter is below algorithm lower bound");
        return run(options.search_parameter);
    }
    return tune_minimum(lower, 4096, target.recall, run);
}

template <typename Adapter>
int run_serial_impl(int argc, char** argv) {
    const Options options =
            parse_cli(argc, argv, true, Adapter::is_nsg, std::min(128, omp_get_max_threads()));
    if (options.tsv) std::cout.rdbuf(std::cerr.rdbuf());
    const std::vector<Config> configs = parse_configs(options.configs);
    const std::vector<Target> targets = parse_targets(
            options.targets, options.recall_at, options.target_recall, options.targets_provided);
    const Matrix base = Adapter::load_base(options);
    const Matrix query = load_bin_as_float(options.query_path, options.data_type);
    const GroundTruth gt = load_ground_truth(options.gt_path);
    validate_evaluation(base, query, gt, targets);

    std::fprintf(stderr, "=== GArena Serial %s Builder ===\n", Adapter::name());
    std::fprintf(stderr, "Dataset: %u vectors, dim=%u; configs=%zu; targets=%zu\n",
                 base.rows, base.dim, configs.size(), targets.size());
    const bool use_color = ::isatty(::fileno(stderr)) != 0;
    const char* yellow = use_color ? "\033[1;33m" : "";
    const char* cyan = use_color ? "\033[1;36m" : "";
    const char* green = use_color ? "\033[1;32m" : "";
    const char* magenta = use_color ? "\033[1;35m" : "";
    const char* reset = use_color ? "\033[0m" : "";
    struct EvaluatedTarget {
        const Target* target;
        Sample sample;
        std::vector<Sample> curve;
        double seconds;
    };
    for (size_t config_index = 0; config_index < configs.size(); ++config_index) {
        const auto config_begin = std::chrono::steady_clock::now();
        omp_set_num_threads(options.build_threads);
        auto built = Adapter::build_serial(base, configs[config_index], options);
        Adapter::save(*built.index, configs[config_index], options.save_index);
        omp_set_num_threads(options.query_threads);
        std::vector<EvaluatedTarget> results;
        results.reserve(targets.size());
        for (const auto& target : targets) {
            const auto begin = std::chrono::steady_clock::now();
            Sample sample = tune<Adapter>(
                    *built.index, 0, query, gt, target, options);
            std::vector<Sample> curve{sample};
            if (!options.curve_probe_ratios.empty()) {
                for (const double ratio : options.curve_probe_ratios) {
                    const int delta = std::max(
                            1, static_cast<int>(std::lround(sample.parameter * ratio)));
                    const int parameter = std::min(4096, sample.parameter + delta);
                    if (parameter != sample.parameter &&
                        std::none_of(curve.begin(), curve.end(), [parameter](const Sample& point) {
                            return point.parameter == parameter;
                        })) {
                        curve.push_back(evaluate<Adapter>(
                                *built.index, 0, parameter, query, gt, target,
                                options.query_threads, options.query_repeats));
                    }
                }
                std::sort(curve.begin(), curve.end(), [](const Sample& a, const Sample& b) {
                    return a.parameter < b.parameter;
                });
            }
            const double eval_s = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - begin).count();
            if (options.tsv) {
                emit_result("serial", target, configs[config_index], built.seconds, -1.0,
                            eval_s, sample);
                if (!options.curve_probe_ratios.empty())
                    for (const auto& point : curve)
                        emit_curve_point("serial", target, configs[config_index], point,
                                         point.parameter == sample.parameter);
            }
            results.push_back({&target, std::move(sample), std::move(curve), eval_s});
        }
        const double wall_s = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - config_begin).count();
        const std::time_t finished_at =
                std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
        std::tm finished_local{};
        ::localtime_r(&finished_at, &finished_local);
        char finished_text[32];
        std::strftime(
                finished_text, sizeof(finished_text), "%Y-%m-%d %H:%M:%S %z", &finished_local);
        std::fprintf(stderr, "\n%s[BUILD]%s %s=%d %s=%d Build time: %.2fs\n",
                     yellow, reset, Adapter::degree_name(), configs[config_index].degree,
                     Adapter::beam_name(), configs[config_index].build_beam, built.seconds);
        for (const auto& result : results) {
            const Target& target = *result.target;
            const Sample& sample = result.sample;
            std::fprintf(stderr,
                    "%s[TARGET]%s %s recall=%.4f search=%d Evaluation time: %.2fs %s%s=%.6f%s\n",
                    cyan, reset, target.name.c_str(), sample.recall, sample.parameter,
                    result.seconds, green,
                    target.objective == Objective::Qps ? "qps" : "latency_ms",
                    target.objective == Objective::Qps ? sample.measurement.qps
                                                       : sample.measurement.latency_ms,
                    reset);
            if (!options.curve_probe_ratios.empty())
                for (const auto& point : result.curve)
                    std::fprintf(stderr,
                            "  [CURVE] search=%d recall=%.4f %s=%.6f%s\n",
                            point.parameter, point.recall,
                            target.objective == Objective::Qps ? "qps" : "latency_ms",
                            target.objective == Objective::Qps ? point.measurement.qps
                                                               : point.measurement.latency_ms,
                            point.parameter == sample.parameter ? " anchor" : "");
        }
        std::fprintf(stderr, "%s[TOTAL]%s %s=%d %s=%d Wall time: %.2fs\n",
                     magenta, reset, Adapter::degree_name(), configs[config_index].degree,
                     Adapter::beam_name(), configs[config_index].build_beam, wall_s);
        std::fprintf(stderr, "[TIME] Configuration completed at: %s\n", finished_text);
        std::fprintf(stderr, "\n");
    }
    std::fflush(stdout);
    return 0;
}

template <typename Adapter>
int run_parallel_impl(int argc, char** argv) {
    const Options options =
            parse_cli(argc, argv, false, Adapter::is_nsg, std::min(128, omp_get_max_threads()));
    if (options.tsv) std::cout.rdbuf(std::cerr.rdbuf());
    const std::vector<Config> configs = parse_configs(options.configs);
    const std::vector<Target> targets = parse_targets(
            options.targets, options.recall_at, options.target_recall, options.targets_provided);
    const Matrix base = Adapter::load_base(options);
    const bool use_color = ::isatty(::fileno(stderr)) != 0;
    const char* yellow = use_color ? "\033[1;33m" : "";
    const char* cyan = use_color ? "\033[1;36m" : "";
    const char* green = use_color ? "\033[1;32m" : "";
    const char* reset = use_color ? "\033[0m" : "";
    const size_t producer = producer_index<Adapter>(configs);
    std::fprintf(stderr, "%s[CONFIGS]%s ", cyan, reset);
    for (size_t i = 0; i < configs.size(); ++i) {
        if (i) std::fprintf(stderr, " | ");
        std::fprintf(stderr, "%s=%d %s=%d", Adapter::degree_name(), configs[i].degree,
                     Adapter::beam_name(), configs[i].build_beam);
    }
    std::fprintf(stderr, "\n%s[PRODUCER]%s %s=%d %s=%d\n", yellow, reset,
                 Adapter::degree_name(), configs[producer].degree, Adapter::beam_name(),
                 configs[producer].build_beam);

    omp_set_num_threads(options.build_threads);
    auto built = Adapter::build_parallel(base, configs, options);
    if (options.tsv) {
        if constexpr (HasSplitBuildStats<Adapter>::value)
            std::printf("batch_summary\t%.6f\t%.6f\t%.6f\t%.6f\t%zu\t%zu\n",
                        built.stats.seconds, built.stats.pq_prepare_seconds,
                        built.stats.graph_build_seconds, built.stats.cache_hit_ratio,
                        built.stats.cache_hits, built.stats.cache_queries);
        else
            std::printf("batch_summary\t%.6f\t%.6f\t%zu\t%zu\n", built.stats.seconds,
                        built.stats.cache_hit_ratio, built.stats.cache_hits,
                        built.stats.cache_queries);
    }
    std::fprintf(stderr, "%s[BUILD]%s Parallel build time: %.2fs\n", yellow, reset,
                 built.stats.seconds);
    std::fprintf(stderr, "%s[CACHE]%s Hit rate: %.2f%% hits=%zu queries=%zu\n", cyan, reset,
                 built.stats.cache_hit_ratio * 100.0, built.stats.cache_hits,
                 built.stats.cache_queries);

    if (!options.query_path.empty()) {
        const Matrix query = load_bin_as_float(options.query_path, options.data_type);
        const GroundTruth gt = load_ground_truth(options.gt_path);
        validate_evaluation(base, query, gt, targets);
        omp_set_num_threads(options.query_threads);
        for (const auto& target : targets)
            for (size_t config_index = 0; config_index < configs.size(); ++config_index) {
                const auto begin = std::chrono::steady_clock::now();
                Sample sample = tune<Adapter>(
                        *built.index, config_index, query, gt, target, options);
                const double eval_s = std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - begin).count();
                if (options.tsv)
                    emit_result("parallel", target, configs[config_index], -1.0,
                                built.stats.seconds, eval_s, sample);
                std::fprintf(stderr,
                        "%s[TARGET]%s %s %s=%d %s=%d recall=%.4f search=%d %s%s=%.6f%s\n",
                        cyan, reset, target.name.c_str(), Adapter::degree_name(),
                        configs[config_index].degree, Adapter::beam_name(),
                        configs[config_index].build_beam, sample.recall, sample.parameter, green,
                        target.objective == Objective::Qps ? "qps" : "latency_ms",
                        target.objective == Objective::Qps ? sample.measurement.qps
                                                           : sample.measurement.latency_ms,
                        reset);
            }
    }
    std::fflush(stdout);
    return 0;
}

template <typename Adapter>
int run_serial(int argc, char** argv) {
    try {
        return run_serial_impl<Adapter>(argc, argv);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "Error: %s\n", error.what());
        return 1;
    }
}

template <typename Adapter>
int run_parallel(int argc, char** argv) {
    try {
        return run_parallel_impl<Adapter>(argc, argv);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "Error: %s\n", error.what());
        return 1;
    }
}

}  // namespace garena::driver
