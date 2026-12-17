// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#include <boost/test/unit_test.hpp>

#include "index.h"
#include "parallel_vamana_builder.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace
{
constexpr size_t N = 256;
constexpr size_t DIM = 16;
constexpr size_t K = 10;

std::vector<float> make_data()
{
    std::mt19937 generator(42);
    std::normal_distribution<float> distribution;
    std::vector<float> data(N * DIM);
    for (auto &value : data)
        value = distribution(generator);
    return data;
}

std::unique_ptr<diskann::Index<float>> make_serial(const std::vector<float> &data, uint32_t r, uint32_t l,
                                                   uint32_t threads)
{
    auto params = std::make_shared<diskann::IndexWriteParameters>(
        diskann::IndexWriteParametersBuilder(l, r).with_alpha(1.2f).with_num_threads(threads).build());
    auto index = std::make_unique<diskann::Index<float>>(diskann::Metric::L2, DIM, N, params, nullptr);
    index->build(data.data(), N, {});
    return index;
}

std::vector<char> read_bytes(const std::string &path)
{
    std::ifstream input(path, std::ios::binary);
    return std::vector<char>(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>());
}

double recall(diskann::Index<float> &index, const std::vector<float> &data, uint32_t search_l)
{
    size_t hits = 0;
    for (size_t query_id = 0; query_id < 24; ++query_id)
    {
        const float *query = data.data() + query_id * DIM;
        std::vector<uint32_t> truth(N);
        std::iota(truth.begin(), truth.end(), 0);
        std::partial_sort(truth.begin(), truth.begin() + K, truth.end(), [&](uint32_t lhs, uint32_t rhs) {
            float lhs_dist = 0, rhs_dist = 0;
            for (size_t dim = 0; dim < DIM; ++dim)
            {
                lhs_dist += std::pow(query[dim] - data[lhs * DIM + dim], 2);
                rhs_dist += std::pow(query[dim] - data[rhs * DIM + dim], 2);
            }
            return lhs_dist < rhs_dist;
        });
        std::vector<uint32_t> result(K);
        index.search(query, K, search_l, result.data());
        for (auto id : result)
            hits += std::find(truth.begin(), truth.begin() + K, id) != truth.begin() + K;
    }
    return static_cast<double>(hits) / (24 * K);
}

double recall(diskann::ParallelVamanaBuilder<float> &builder, size_t config, const std::vector<float> &data,
              uint32_t search_l)
{
    size_t hits = 0;
    for (size_t query_id = 0; query_id < 24; ++query_id)
    {
        const float *query = data.data() + query_id * DIM;
        std::vector<uint32_t> truth(N);
        std::iota(truth.begin(), truth.end(), 0);
        std::partial_sort(truth.begin(), truth.begin() + K, truth.end(), [&](uint32_t lhs, uint32_t rhs) {
            float lhs_dist = 0, rhs_dist = 0;
            for (size_t dim = 0; dim < DIM; ++dim)
            {
                lhs_dist += std::pow(query[dim] - data[lhs * DIM + dim], 2);
                rhs_dist += std::pow(query[dim] - data[rhs * DIM + dim], 2);
            }
            return lhs_dist < rhs_dist;
        });
        std::vector<uint32_t> result(K);
        builder.search(config, query, K, search_l, result.data());
        for (auto id : result)
            hits += std::find(truth.begin(), truth.begin() + K, id) != truth.begin() + K;
    }
    return static_cast<double>(hits) / (24 * K);
}
} // namespace

BOOST_AUTO_TEST_SUITE(ParallelVamanaBuilder_tests)

BOOST_AUTO_TEST_CASE(single_config_matches_official_graph_degree_and_recall)
{
    const auto data = make_data();
    auto serial = make_serial(data, 12, 24, 1);
    diskann::ParallelVamanaBuilder<float> parallel(data.data(), N, DIM, DIM, diskann::Metric::L2, {{12, 24, 1.2f}},
                                                   1, 0);
    BOOST_TEST(parallel.build().success);

    const std::string serial_path = "/tmp/diskann_serial_single.graph";
    const std::string parallel_prefix = "/tmp/diskann_parallel_single.graph";
    const std::string parallel_path = parallel_prefix + "_R12_L24";
    serial->save(serial_path.c_str());
    parallel.save(0, parallel_prefix);
    const auto serial_graph = read_bytes(serial_path);
    const auto parallel_graph = read_bytes(parallel_path);
    BOOST_TEST(serial_graph == parallel_graph, boost::test_tools::per_element());

    uint32_t max_degree = 0;
    std::copy_n(parallel_graph.data() + sizeof(size_t), sizeof(max_degree), reinterpret_cast<char *>(&max_degree));
    BOOST_TEST(max_degree <= 12U);
    BOOST_TEST(recall(*serial, data, 32) == recall(parallel, 0, data, 32), boost::test_tools::tolerance(1e-6));

    std::remove(serial_path.c_str());
    std::remove((serial_path + ".data").c_str());
    std::remove(parallel_path.c_str());
}

BOOST_AUTO_TEST_CASE(each_multi_config_recall_tracks_corresponding_serial)
{
    const auto data = make_data();
    const std::vector<diskann::VamanaConfig> configs{{8, 20, 1.2f}, {16, 32, 1.2f}};
    diskann::ParallelVamanaBuilder<float> parallel(data.data(), N, DIM, DIM, diskann::Metric::L2, configs, 2, 128);
    const auto result = parallel.build();
    BOOST_TEST(result.success);
    BOOST_TEST(result.total_cache_queries > 0U);

    for (size_t config = 0; config < configs.size(); ++config)
    {
        auto serial = make_serial(data, configs[config].R, configs[config].L, 2);
        const double serial_recall = recall(*serial, data, 40);
        const double parallel_recall = recall(parallel, config, data, 40);
        BOOST_TEST(parallel_recall >= 0.70);
        BOOST_TEST(std::abs(parallel_recall - serial_recall) <= 0.15);
    }
}

BOOST_AUTO_TEST_CASE(identical_single_thread_graphs_match_with_cache_fallback)
{
    const auto data = make_data();
    const std::vector<diskann::VamanaConfig> configs(4, diskann::VamanaConfig{12, 24, 1.0f});

    diskann::ParallelVamanaBuilder<float> unlimited(data.data(), N, DIM, DIM, diskann::Metric::L2, configs, 1, 0);
    const auto unlimited_result = unlimited.build();
    BOOST_TEST(unlimited_result.success);
    BOOST_TEST(unlimited_result.total_cache_hits > 0U);

    std::vector<char> reference_graph;
    for (size_t config = 0; config < configs.size(); ++config)
    {
        const std::string prefix = "/tmp/diskann_parallel_identical_" + std::to_string(config);
        const std::string path = prefix + "_R12_L24";
        unlimited.save(config, prefix);
        const auto graph = read_bytes(path);
        if (config == 0)
            reference_graph = graph;
        else
            BOOST_TEST(graph == reference_graph, boost::test_tools::per_element());
        std::remove(path.c_str());
    }

    diskann::ParallelVamanaBuilder<float> bounded(data.data(), N, DIM, DIM, diskann::Metric::L2, configs, 1, 1);
    const auto bounded_result = bounded.build();
    BOOST_TEST(bounded_result.success);
    BOOST_TEST(bounded_result.skipped_cache_inserts > 0U);
    const std::string bounded_prefix = "/tmp/diskann_parallel_bounded";
    const std::string bounded_path = bounded_prefix + "_R12_L24";
    bounded.save(0, bounded_prefix);
    BOOST_TEST(read_bytes(bounded_path) == reference_graph, boost::test_tools::per_element());
    std::remove(bounded_path.c_str());
}

BOOST_AUTO_TEST_SUITE_END()
