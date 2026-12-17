// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#include "parallel_vamana_builder.h"
#include "in_mem_graph_store.h"
#include "moodycamel_queue.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <thread>
#include <tuple>

namespace diskann
{

template <typename T>
ParallelVamanaBuilder<T>::ParallelVamanaBuilder(const T *data, size_t num_points, size_t dim, size_t aligned_dim,
                                                Metric metric, const std::vector<VamanaConfig> &configs,
                                                uint32_t num_threads, size_t cache_capacity,
                                                uint32_t initial_search_l, uint32_t query_threads,
                                                size_t max_pending_caches)
    : _data(data), _num_points(num_points), _dim(dim), _aligned_dim(aligned_dim), _metric(metric), _configs(configs),
      _producer_idx(0), _num_threads(num_threads == 0 ? 1 : num_threads), _initial_search_l(initial_search_l),
      _query_threads(query_threads), _cache_capacity(cache_capacity),
      _max_pending_caches(max_pending_caches == 0 ? std::max<size_t>(2, 2 * _num_threads) : max_pending_caches)
{
    if (_configs.empty())
        throw ANNException("ParallelVamanaBuilder requires at least one configuration", -1);
    if (_num_points == 0)
        throw ANNException("ParallelVamanaBuilder requires at least one point", -1);

    const auto workload_key = [](const VamanaConfig &config)
    {
        const uint64_t effective_degree = std::min<uint64_t>(config.R, config.L);
        return std::make_tuple(static_cast<uint64_t>(config.L) * effective_degree, config.L, effective_degree,
                               config.R);
    };
    for (size_t i = 1; i < _configs.size(); ++i)
    {
        if (workload_key(_configs[i]) > workload_key(_configs[_producer_idx]))
            _producer_idx = i;
    }

    _indexes.resize(_configs.size());
    for (size_t i = 0; i < _configs.size(); ++i)
        _indexes[i].config = _configs[i];

    std::cout << "[ParallelVamanaBuilder] " << _configs.size() << " configs, " << _num_points << " points, dim="
              << _dim << ", aligned_dim=" << _aligned_dim << ", threads=" << _num_threads
              << ", cache_capacity=" << _cache_capacity << std::endl;
}

template <typename T>
ParallelVamanaBuilder<T>::ParallelVamanaBuilder(std::shared_ptr<AbstractDataStore<T>> data_store,
                                                std::shared_ptr<AbstractDataStore<T>> pq_data_store,
                                                size_t num_points, size_t dim, size_t num_pq_chunks, Metric metric,
                                                const std::vector<VamanaConfig> &configs, uint32_t num_threads,
                                                size_t cache_capacity, uint32_t initial_search_l,
                                                uint32_t query_threads, size_t max_pending_caches)
    : ParallelVamanaBuilder(nullptr, num_points, dim, data_store == nullptr ? dim : data_store->get_aligned_dim(),
                            metric, configs, num_threads, cache_capacity, initial_search_l, query_threads,
                            max_pending_caches)
{
    if (data_store == nullptr || pq_data_store == nullptr)
        throw ANNException("ParallelVamanaBuilder requires non-null shared data stores", -1);
    if (data_store->capacity() < num_points || pq_data_store->capacity() < num_points)
        throw ANNException("ParallelVamanaBuilder shared data stores are smaller than the dataset", -1);
    _shared_data_store = std::move(data_store);
    _shared_pq_data_store = std::move(pq_data_store);
    _num_pq_chunks = num_pq_chunks;
}

template <typename T> ParallelVamanaBuilder<T>::~ParallelVamanaBuilder() = default;

template <typename T> void ParallelVamanaBuilder<T>::prepare_index(IndexState<T> &state)
{
    auto write_params =
        std::make_shared<IndexWriteParameters>(IndexWriteParametersBuilder(state.config.L, state.config.R)
                                                   .with_alpha(state.config.alpha)
                                                   .with_saturate_graph(false)
                                                   .with_num_threads(_num_threads)
                                                   .build());
    if (_shared_data_store != nullptr)
    {
        const auto index_config = IndexConfigBuilder()
                                      .with_metric(_metric)
                                      .with_dimension(_dim)
                                      .with_max_points(_num_points)
                                      .with_index_write_params(write_params)
                                      .is_pq_dist_build(true)
                                      .with_num_pq_chunks(_num_pq_chunks)
                                      .with_data_type(diskann_type_to_name<T>())
                                      .build();
        const size_t graph_degree =
            static_cast<size_t>(state.config.R * defaults::GRAPH_SLACK_FACTOR * 1.05);
        state.index = std::make_unique<Index<T>>(
            index_config, _shared_data_store,
            std::make_unique<InMemGraphStore>(_num_points, graph_degree), _shared_pq_data_store);
    }
    else
    {
        state.index = std::make_unique<Index<T>>(_metric, _dim, _num_points, write_params, nullptr);
    }
    auto &index = *state.index;
    index._nd = _num_points;
    if (_shared_data_store == nullptr)
        index._data_store->populate_data(_data, static_cast<location_t>(_num_points));
    index._start = index.calculate_entry_point();
    const uint32_t scratch_count = std::max(5 + _num_threads, _query_threads);
    const uint32_t search_l = std::max(state.config.L, _initial_search_l);
    index.initialize_query_scratch(scratch_count, search_l, state.config.L, state.config.R,
                                   defaults::MAX_OCCLUSION_SIZE, _dim);
}

template <typename T>
void ParallelVamanaBuilder<T>::build_node(IndexState<T> &state, uint32_t node, DistanceRecorder *recorder,
                                          DistanceCacheLookup *cache_lookup,
                                          typename Index<T>::BuildStageProfile *build_profile)
{
    auto &index = *state.index;
    ScratchStoreManager<InMemQueryScratch<T>> manager(index._query_scratch);
    auto scratch = manager.scratch_space();
    std::vector<uint32_t> pruned_list;
    index.search_for_point_and_prune(node, state.config.L, pruned_list, scratch, false, 0, recorder, cache_lookup,
                                     build_profile);
    const auto graph_update_begin = std::chrono::steady_clock::now();
    {
        LockGuard guard(index._locks[node]);
        index._graph_store->set_neighbours(node, pruned_list);
    }
    index.inter_insert(node, pruned_list, scratch);
    if (build_profile != nullptr)
        build_profile->graph_update_ns += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() -
                                                                 graph_update_begin)
                .count());
}

template <typename T> void ParallelVamanaBuilder<T>::cleanup_index(IndexState<T> &state)
{
    auto &index = *state.index;
#pragma omp parallel for schedule(dynamic, 2048) num_threads(_num_threads)
    for (int64_t node = 0; node < static_cast<int64_t>(_num_points); ++node)
    {
        if (index._graph_store->get_neighbours(static_cast<location_t>(node)).size() <= state.config.R)
            continue;

        ScratchStoreManager<InMemQueryScratch<T>> manager(index._query_scratch);
        auto scratch = manager.scratch_space();
        tsl::robin_set<uint32_t> seen;
        std::vector<Neighbor> pool;
        std::vector<uint32_t> new_neighbors;
        for (auto neighbor : index._graph_store->get_neighbours(static_cast<location_t>(node)))
        {
            if (neighbor != static_cast<uint32_t>(node) && seen.insert(neighbor).second)
                pool.emplace_back(neighbor, index._data_store->get_distance(static_cast<uint32_t>(node), neighbor));
        }
        index.prune_neighbors(static_cast<uint32_t>(node), pool, new_neighbors, scratch);
        index._graph_store->set_neighbours(static_cast<location_t>(node), new_neighbors);
    }
    index._has_built = true;
}

template <typename T> void ParallelVamanaBuilder<T>::parallel_link()
{
    if (_configs.size() == 1)
    {
        if (_shared_data_store != nullptr)
        {
            prepare_index(_indexes[0]);
            _indexes[0].index->link();
            return;
        }
        auto write_params =
            std::make_shared<IndexWriteParameters>(IndexWriteParametersBuilder(_configs[0].L, _configs[0].R)
                                                       .with_alpha(_configs[0].alpha)
                                                       .with_saturate_graph(false)
                                                       .with_num_threads(_num_threads)
                                                       .build());
        _indexes[0].index = std::make_unique<Index<T>>(_metric, _dim, _num_points, write_params, nullptr);
        _indexes[0].index->build(_data, _num_points, {});
        return;
    }

    for (auto &state : _indexes)
        prepare_index(state);

    struct ProducerResult
    {
        std::unique_ptr<PerVectorCache> cache;
        uint32_t node_id;
    };

    moodycamel::ConcurrentQueue<uint32_t> production_queue;
    moodycamel::ConcurrentQueue<ProducerResult> consumption_queue;
    std::atomic<bool> workers_done(false);
    std::atomic<size_t> pending_tasks(0);
    std::atomic<size_t> processed_vectors(0);
    std::atomic<size_t> queued_caches(0);
    std::vector<std::vector<typename Index<T>::BuildStageProfile>> worker_profiles(
        _num_threads, std::vector<typename Index<T>::BuildStageProfile>(_configs.size()));

    for (uint32_t node = 0; node < _num_points; ++node)
    {
        production_queue.enqueue(node);
        pending_tasks.fetch_add(1, std::memory_order_relaxed);
    }

    std::vector<std::thread> workers;
    for (uint32_t thread = 0; thread < _num_threads; ++thread)
    {
        workers.emplace_back([&, thread]() {
            uint32_t node = 0;
            ProducerResult task;
            while (!workers_done.load(std::memory_order_relaxed))
            {
                if (consumption_queue.try_dequeue(task))
                {
                    queued_caches.fetch_sub(1, std::memory_order_acq_rel);
                    pending_tasks.fetch_sub(1, std::memory_order_acq_rel);
                    for (size_t config = 0; config < _configs.size(); ++config)
                    {
                        if (config == _producer_idx)
                            continue;
                        DistanceCacheLookup lookup(*task.cache);
                        build_node(_indexes[config], task.node_id, nullptr, &lookup,
                                   &worker_profiles[thread][config]);
                        _global_stats.accumulate(lookup.stats());
                    }
                    processed_vectors.fetch_add(1, std::memory_order_relaxed);
                }
                else
                {
                    size_t queue_depth = queued_caches.load(std::memory_order_relaxed);
                    bool reserved_slot = false;
                    while (queue_depth < _max_pending_caches)
                    {
                        if (queued_caches.compare_exchange_weak(queue_depth, queue_depth + 1,
                                                                std::memory_order_acq_rel))
                        {
                            reserved_slot = true;
                            break;
                        }
                    }
                    if (!reserved_slot)
                    {
                        std::this_thread::yield();
                        continue;
                    }
                    if (!production_queue.try_dequeue(node))
                    {
                        queued_caches.fetch_sub(1, std::memory_order_acq_rel);
                        std::this_thread::yield();
                        continue;
                    }
                    pending_tasks.fetch_sub(1, std::memory_order_acq_rel);
                    DistanceRecorder recorder(_cache_capacity);
                    build_node(_indexes[_producer_idx], node, &recorder, nullptr,
                               &worker_profiles[thread][_producer_idx]);
                    _skipped_cache_inserts.fetch_add(recorder.skipped_inserts(), std::memory_order_relaxed);
                    _total_cache_entries.fetch_add(recorder.cache_size(), std::memory_order_relaxed);
                    _produced_caches.fetch_add(1, std::memory_order_relaxed);
                    consumption_queue.enqueue(ProducerResult{recorder.release_cache(), node});
                    pending_tasks.fetch_add(1, std::memory_order_acq_rel);
                    size_t peak = _peak_queue_depth.load(std::memory_order_relaxed);
                    const size_t current = queued_caches.load(std::memory_order_relaxed);
                    while (peak < current &&
                           !_peak_queue_depth.compare_exchange_weak(peak, current, std::memory_order_relaxed))
                    {
                    }
                }
            }
        });
    }

    while (pending_tasks.load(std::memory_order_relaxed) != 0 ||
           processed_vectors.load(std::memory_order_relaxed) != _num_points)
        std::this_thread::sleep_for(std::chrono::milliseconds(10));

    workers_done.store(true, std::memory_order_release);
    for (auto &worker : workers)
        worker.join();

    for (size_t config = 0; config < _configs.size(); ++config)
    {
        typename Index<T>::BuildStageProfile total;
        for (const auto &thread_profile : worker_profiles)
        {
            total.greedy_search_ns += thread_profile[config].greedy_search_ns;
            total.prune_ns += thread_profile[config].prune_ns;
            total.graph_update_ns += thread_profile[config].graph_update_ns;
        }
        std::cout << "[PROFILE] stage=parallel_graph config=" << config
                  << " greedy_thread_seconds=" << total.greedy_search_ns / 1e9
                  << " prune_thread_seconds=" << total.prune_ns / 1e9
                  << " graph_update_thread_seconds=" << total.graph_update_ns / 1e9 << std::endl;
    }

    for (size_t config = 0; config < _indexes.size(); ++config)
    {
        auto &state = _indexes[config];
        cleanup_index(state);
        size_t min_degree = std::numeric_limits<size_t>::max();
        size_t max_degree = 0;
        uint64_t total_degree = 0;
        uint64_t adjacency_hash = 1469598103934665603ULL;
        for (location_t node = 0; node < _num_points; ++node)
        {
            const auto &neighbors = state.index->_graph_store->get_neighbours(node);
            min_degree = std::min(min_degree, neighbors.size());
            max_degree = std::max(max_degree, neighbors.size());
            total_degree += neighbors.size();
            adjacency_hash ^= node;
            adjacency_hash *= 1099511628211ULL;
            for (const auto neighbor : neighbors)
            {
                adjacency_hash ^= neighbor;
                adjacency_hash *= 1099511628211ULL;
            }
        }
        std::cout << "[PROFILE] stage=parallel_graph_stats config=" << config << " min_degree=" << min_degree
                  << " max_degree=" << max_degree
                  << " average_degree=" << static_cast<double>(total_degree) / _num_points
                  << " adjacency_hash=" << adjacency_hash << std::endl;
    }
}

template <typename T> ParallelBuildResult ParallelVamanaBuilder<T>::build()
{
    ParallelBuildResult result;
    const auto begin = std::chrono::steady_clock::now();
    parallel_link();
    result.total_build_time_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    result.cache_hit_ratio = _global_stats.hit_ratio();
    result.total_cache_hits = _global_stats.total_hits.load();
    result.total_cache_queries = _global_stats.total_queries.load();
    result.skipped_cache_inserts = _skipped_cache_inserts.load();
    const size_t produced = _produced_caches.load();
    result.average_cache_entries =
        produced == 0 ? 0.0 : static_cast<double>(_total_cache_entries.load()) / static_cast<double>(produced);
    result.peak_queue_depth = _peak_queue_depth.load();
    result.producer_config_idx = _producer_idx;
    result.success = true;

    std::cout << "[ParallelVamanaBuilder] build time=" << std::fixed << std::setprecision(3)
              << result.total_build_time_s << "s, cache hit ratio=" << std::setprecision(2)
              << result.cache_hit_ratio * 100.0 << "%, skipped inserts=" << result.skipped_cache_inserts
              << ", average entries=" << result.average_cache_entries
              << ", peak queue depth=" << result.peak_queue_depth << std::endl;
    return result;
}

template <typename T>
std::pair<uint32_t, uint32_t> ParallelVamanaBuilder<T>::search(size_t config_idx, const T *query, size_t K,
                                                               uint32_t search_L, uint32_t *result_ids,
                                                               float *result_dists)
{
    if (config_idx >= _indexes.size() || !_indexes[config_idx].index)
        return {0, 0};
    return _indexes[config_idx].index->search(query, K, search_L, result_ids, result_dists);
}

template <typename T> void ParallelVamanaBuilder<T>::save(size_t config_idx, const std::string &prefix)
{
    if (config_idx >= _indexes.size() || !_indexes[config_idx].index)
        return;
    auto &state = _indexes[config_idx];
    const std::string graph_file =
        prefix + "_R" + std::to_string(state.config.R) + "_L" + std::to_string(state.config.L);
    state.index->_graph_store->store(graph_file, _num_points, 0, state.index->_start);
}

template class ParallelVamanaBuilder<float>;
template class ParallelVamanaBuilder<uint8_t>;
template class ParallelVamanaBuilder<int8_t>;

} // namespace diskann
