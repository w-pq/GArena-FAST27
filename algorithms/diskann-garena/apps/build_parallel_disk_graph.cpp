// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#include <algorithm>
#include <chrono>
#include <iostream>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

#include <boost/program_options.hpp>
#include <omp.h>

#include "index_factory.h"
#include "parallel_vamana_builder.h"
#include "pq.h"
#include "program_options_utils.hpp"
#include "driver/common.h"
#include "utils.h"

namespace po = boost::program_options;

template <typename T>
int build_parallel_graph(const std::string &data_path, const std::string &artifact_prefix,
                         diskann::Metric metric, const std::vector<garena::driver::Config> &input_configs,
                         float alpha, uint32_t pq_chunks, uint32_t build_threads, size_t cache_capacity,
                         size_t max_pending_caches, bool use_opq)
{
    using Clock = std::chrono::steady_clock;
    uint64_t num_points = 0;
    uint64_t dim = 0;
    diskann::get_bin_metadata(data_path, num_points, dim);
    if (num_points == 0 || dim == 0)
        throw diskann::ANNException("Input data is empty", -1);
    if (pq_chunks == 0 || pq_chunks > dim)
        throw diskann::ANNException("PQ chunks must be in [1, dimension]", -1);

    const std::string pivots_file = artifact_prefix + "_pq_pivots.bin";
    const std::string compressed_file = artifact_prefix + "_pq_compressed.bin";
    const double sample_rate =
        std::min(1.0, static_cast<double>(MAX_PQ_TRAINING_SET_SIZE) / static_cast<double>(num_points));

    const auto prepare_begin = Clock::now();
    diskann::generate_quantized_data<T>(data_path, pivots_file, compressed_file, metric, sample_rate, pq_chunks,
                                        use_opq);

    auto data_store = diskann::IndexFactory::construct_datastore<T>(
        diskann::DataStoreStrategy::MEMORY, num_points, dim, metric);
    data_store->populate_data(data_path, 0);

    auto pq_store = diskann::IndexFactory::construct_pq_datastore<T>(
        diskann::DataStoreStrategy::MEMORY, num_points, dim, metric, pq_chunks, use_opq);
    pq_store->load_precomputed(pivots_file, compressed_file);
    const double prepare_seconds = std::chrono::duration<double>(Clock::now() - prepare_begin).count();
    std::cout << "[PROFILE] stage=shared_data_prepare basis=wall seconds=" << prepare_seconds
              << " points=" << num_points << " dim=" << dim << " pq_chunks=" << pq_chunks << std::endl;

    std::vector<diskann::VamanaConfig> configs;
    configs.reserve(input_configs.size());
    uint32_t initial_search_l = 0;
    for (const auto &config : input_configs)
    {
        configs.emplace_back(static_cast<uint32_t>(config.degree), static_cast<uint32_t>(config.build_beam), alpha);
        initial_search_l = std::max(initial_search_l, static_cast<uint32_t>(config.build_beam));
    }
    diskann::ParallelVamanaBuilder<T> builder(
        std::move(data_store), std::move(pq_store), num_points, dim, pq_chunks, metric, configs, build_threads,
        cache_capacity, initial_search_l, 0, max_pending_caches);
    const auto result = builder.build();
    std::cout << "[PROFILE] stage=parallel_graph_total basis=wall seconds=" << result.total_build_time_s
              << " configs=" << configs.size() << " producer=" << result.producer_config_idx
              << " cache_hits=" << result.total_cache_hits << " cache_queries=" << result.total_cache_queries
              << " cache_hit_ratio=" << result.cache_hit_ratio
              << " skipped_inserts=" << result.skipped_cache_inserts
              << " average_cache_entries=" << result.average_cache_entries
              << " peak_queue_depth=" << result.peak_queue_depth << std::endl;
    return result.success ? 0 : -1;
}

int main(int argc, char **argv)
{
    std::string data_type;
    std::string dist_fn;
    std::string data_path;
    std::string artifact_prefix;
    std::string configs_text;
    uint32_t QD = 64;
    uint32_t build_pq = 64;
    uint32_t disk_pq = 0;
    uint32_t build_threads = omp_get_num_procs();
    uint64_t cache_capacity = 20000;
    uint64_t max_pending_caches = 0;
    float alpha = 1.0f;
    bool use_opq = false;

    po::options_description desc{
        program_options_utils::make_program_description(
            "build_parallel_disk_graph", "Build multiple graph-only DiskANN indices with shared PQ artifacts.")};
    desc.add_options()("help,h", "Print information on arguments")(
        "data_type", po::value<std::string>(&data_type)->required(), program_options_utils::DATA_TYPE_DESCRIPTION)(
        "dist_fn", po::value<std::string>(&dist_fn)->required(),
        program_options_utils::DISTANCE_FUNCTION_DESCRIPTION)(
        "data_path", po::value<std::string>(&data_path)->required(), program_options_utils::INPUT_DATA_PATH)(
        "artifact_prefix", po::value<std::string>(&artifact_prefix)->required(),
        "Explicit prefix for shared PQ pivots and compressed vectors")(
        "configs", po::value<std::string>(&configs_text)->required(),
        "Comma-separated Vamana configurations in R:L format")(
        "alpha", po::value<float>(&alpha)->default_value(1.0f), "Vamana pruning alpha")(
        "QD", po::value<uint32_t>(&QD)->default_value(64), "Search PQ chunks; must equal build_PQ_bytes")(
        "build_PQ_bytes", po::value<uint32_t>(&build_pq)->default_value(64),
        program_options_utils::BUIlD_GRAPH_PQ_BYTES)(
        "PQ_disk_bytes", po::value<uint32_t>(&disk_pq)->default_value(0),
        "Unsupported for graph-only builds; must be zero")(
        "build_threads", po::value<uint32_t>(&build_threads)->default_value(omp_get_num_procs()),
        program_options_utils::NUMBER_THREADS_DESCRIPTION)(
        "cache_capacity", po::value<uint64_t>(&cache_capacity)->default_value(20000),
        "Maximum producer distances retained per node; zero means unlimited")(
        "max_pending_caches", po::value<uint64_t>(&max_pending_caches)->default_value(0),
        "Maximum queued producer caches; zero uses twice the worker count")(
        "use_opq", po::bool_switch(&use_opq)->default_value(false), program_options_utils::USE_OPQ);

    try
    {
        po::variables_map vm;
        po::store(po::parse_command_line(argc, argv, desc), vm);
        if (vm.count("help"))
        {
            std::cout << desc;
            return 0;
        }
        po::notify(vm);

        const std::vector<garena::driver::Config> configs = garena::driver::parse_configs(configs_text);
        if (alpha < 1.0f)
            throw diskann::ANNException("alpha must be at least 1", -1);
        if (QD == 0 || QD != build_pq)
            throw diskann::ANNException("QD and build_PQ_bytes must be equal and non-zero for shared PQ", -1);
        if (disk_pq != 0)
            throw diskann::ANNException("PQ_disk_bytes is unsupported in graph-only mode", -1);

        diskann::Metric metric;
        if (dist_fn == "l2")
            metric = diskann::Metric::L2;
        else
            throw diskann::ANNException("Only l2 is supported by this graph-only shared-PQ path", -1);

        const auto workload_key = [](const garena::driver::Config &config)
        {
            const uint64_t effective_degree =
                std::min<uint64_t>(static_cast<uint64_t>(config.degree), static_cast<uint64_t>(config.build_beam));
            return std::make_tuple(static_cast<uint64_t>(config.build_beam) * effective_degree, config.build_beam,
                                   effective_degree, config.degree);
        };
        const size_t producer = static_cast<size_t>(
            std::max_element(configs.begin(), configs.end(), [&](const auto &left, const auto &right)
                             { return workload_key(left) < workload_key(right); }) -
            configs.begin());
        std::cout << "[CONFIGS] ";
        for (size_t i = 0; i < configs.size(); ++i)
        {
            if (i != 0)
                std::cout << " | ";
            std::cout << "R=" << configs[i].degree << " L=" << configs[i].build_beam;
        }
        std::cout << std::endl;
        std::cout << "[PRODUCER] index=" << producer << " R=" << configs[producer].degree
                  << " L=" << configs[producer].build_beam << " alpha=" << alpha << std::endl;

        if (data_type == "uint8")
            return build_parallel_graph<uint8_t>(data_path, artifact_prefix, metric, configs, alpha, build_pq,
                                                 build_threads, cache_capacity, max_pending_caches, use_opq);
        if (data_type == "int8")
            return build_parallel_graph<int8_t>(data_path, artifact_prefix, metric, configs, alpha, build_pq,
                                                build_threads, cache_capacity, max_pending_caches, use_opq);
        if (data_type == "float")
            return build_parallel_graph<float>(data_path, artifact_prefix, metric, configs, alpha, build_pq,
                                               build_threads, cache_capacity, max_pending_caches, use_opq);
        throw diskann::ANNException("Unsupported data type", -1);
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << std::endl;
        return -1;
    }
}
