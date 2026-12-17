/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <faiss/IndexHNSW.h>

#include <omp.h>
#include <string>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <algorithm>
#include <memory>
#include <thread>
#include <atomic>
#include <chrono>
#include <stdexcept>
#include <fstream>

#include "faiss/concurrentqueue.h"

#include <faiss/impl/BuildTaskProfile.h>
#include <faiss/impl/Fig13Placement.h>
#include <faiss/impl/AuxIndexStructures.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/utils/utils.h>

#include <vector>
#include <iomanip>
#include <sstream>
#include <fstream>
#include <unistd.h>

namespace faiss {

using storage_idx_t = HNSW::storage_idx_t;

/**************************************************************
 * add / search blocks of descriptors
 **************************************************************/

// IndexHNSW.cpp defines storage_distance_computer.
// Forward declaration
DistanceComputer* storage_distance_computer(const Index* storage);

namespace {

// Estimated bytes per cache entry
constexpr size_t BYTES_PER_CACHE_ENTRY = 20;

// Format the current timestamp as YYYY-MM-DD HH:MM:SS.
std::string get_current_timestamp() {
    auto now = std::chrono::system_clock::now();
    auto time_t = std::chrono::system_clock::to_time_t(now);
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        now.time_since_epoch()) % 1000;
    
    std::tm* tm_info = std::localtime(&time_t);
    char buffer[32];
    std::strftime(buffer, sizeof(buffer), "%Y-%m-%d %H:%M:%S", tm_info);
    
    std::ostringstream oss;
    oss << buffer << "." << std::setfill('0') << std::setw(3) << ms.count();
    return oss.str();
}

} // namespace
void hnsw_add_vertices_queue_based(
        std::vector<IndexHNSW*>& indexes,
        size_t n0,
        size_t n,
        const float* x,
        bool verbose,
        int num_threads,
        size_t cache_capacity,
        size_t scheduler_window,
        bool analysis_mode,
        bool enable_stats,
        double max_progress,
        const std::string& hit_ratio_log_path,
        double hit_ratio_interval,
        BuildStats* out_stats,
        bool fig13_march) {
    // Per-vector distance computation counts for profiling
    std::vector<size_t> vector_distance_counts;
    // Per-vector cache sizes for profiling
    std::vector<size_t> vector_cache_sizes;
    // Atomic cache hit counters for profiling
    std::atomic<size_t> analysis_total_hits{0};
    std::atomic<size_t> analysis_total_queries{0};
    // Enable hit stats collection when analysis_mode or hit_ratio logging is requested
    bool collect_hit_stats = analysis_mode || hit_ratio_interval > 0 || enable_stats;
    // Select analysis mode from the argument.
    if (analysis_mode) {
        vector_distance_counts.resize(n, 0);  // Reset all per-vector distance computation counts.
        vector_cache_sizes.resize(n, 0);      // Reset all per-vector cache sizes.
    }
    if (n == 0) {
        return;
    }
    FAISS_THROW_IF_NOT_MSG(
            scheduler_window > 0, "scheduler_window must be positive");

    size_t d = indexes[0]->d;
    size_t ntotal = n0 + n;
    double t0 = getmillisecs();

    // Background hit ratio logger. Start logging from the first non-zero
    // consumer sample so CSVs do not contain producer-only 0/0/0 rows.
    std::atomic<bool> logger_stop{false};
    std::thread logger_thread;
    bool hit_log_started = false;
    auto hit_log_start_time = std::chrono::steady_clock::time_point{};
    size_t last_logged_hits = 0;
    size_t last_logged_total = 0;
    auto append_hit_ratio_sample = [&](std::chrono::steady_clock::time_point now) {
        size_t h = analysis_total_hits.load(std::memory_order_relaxed);
        size_t t = analysis_total_queries.load(std::memory_order_relaxed);
        if (t == 0) {
            return;
        }
        if (!hit_log_started) {
            hit_log_started = true;
            hit_log_start_time = now;
        }
        if (h == last_logged_hits && t == last_logged_total) {
            return;
        }

        size_t window_hits = h - last_logged_hits;
        size_t window_total = t - last_logged_total;
        double elapsed = std::chrono::duration<double>(now - hit_log_start_time).count();
        double ratio = (double)h / t;
        double window_ratio = window_total > 0 ? (double)window_hits / window_total : 0.0;

        std::ofstream log(hit_ratio_log_path, std::ios::app);
        if (log.is_open()) {
            log << elapsed << "," << h << "," << t << "," << ratio << ","
                << window_hits << "," << window_total << "," << window_ratio << "\n";
        }
        last_logged_hits = h;
        last_logged_total = t;
    };
    if (!hit_ratio_log_path.empty() && hit_ratio_interval > 0) {
        std::ofstream ofs(hit_ratio_log_path, std::ios::trunc);
        if (ofs.is_open()) {
            ofs << "elapsed_s,hits,total,hit_ratio,window_hits,window_total,window_hit_ratio\n";
            ofs.close();
            printf("[queue] Hit ratio log: %s (interval: %.1f s)\n",
                   hit_ratio_log_path.c_str(), hit_ratio_interval);
        }
        logger_thread = std::thread([&]() {
            while (!logger_stop.load(std::memory_order_relaxed)) {
                std::this_thread::sleep_for(
                    std::chrono::milliseconds((int)(hit_ratio_interval * 1000)));
                if (logger_stop.load(std::memory_order_relaxed)) break;
                append_hit_ratio_sample(std::chrono::steady_clock::now());
            }
        });
    }
    
    // Build function logging is disabled.
    // if (verbose) {
    //     printf("hnsw_add_vertices_queue_based: adding %zd elements with %d threads (unified pool)\n",
    //            n,
    //            num_threads);
    // }

    int max_level = indexes[0]->hnsw.prepare_level_tab(n, false);
    for (size_t i = 1; i < indexes.size(); ++i) {
        indexes[i]->hnsw.levels = indexes[0]->hnsw.levels;
        indexes[i]->hnsw.offsets = indexes[0]->hnsw.offsets;
        // Determine the maximum neighbor storage required for this index.
        // Indexes with different M values may require different amounts of storage.
        size_t max_neighbors_size = indexes[0]->hnsw.neighbors.size();
        // Check whether this index's cum_nneighbor_per_level requires more space.
        if (!indexes[i]->hnsw.offsets.empty()) {
            size_t last_offset = indexes[i]->hnsw.offsets.back();
            // Calculate the maximum neighbor storage for this index's M.
            int max_level_for_index = 0;
            for (size_t j = 0; j < indexes[i]->hnsw.levels.size(); ++j) {
                if (indexes[i]->hnsw.levels[j] > max_level_for_index) {
                    max_level_for_index = indexes[i]->hnsw.levels[j];
                }
            }
            if (max_level_for_index > 0) {
                // Check the size of cum_nneighbor_per_level.
                indexes[i]->hnsw.ensure_cum_nneighbor_per_level_size(max_level_for_index);
                size_t max_cum_neighbors = indexes[i]->hnsw.cum_nb_neighbors(max_level_for_index);
                size_t required_size = last_offset + max_cum_neighbors;
                if (required_size > max_neighbors_size) {
                    max_neighbors_size = required_size;
                }
            }
        }
        indexes[i]->hnsw.neighbors.resize(max_neighbors_size, -1);
    }

    if (verbose) {
        // Per-level logging is disabled.
        // printf("  max_level = %d\n", max_level);
    }

    // Allocate locks.
    std::vector<std::vector<omp_lock_t>> locks;
    double lock_init_start = getmillisecs();
    try {
        locks.resize(indexes.size());
        
        // Check the vector size limit.
        size_t max_vector_size = std::vector<omp_lock_t>().max_size();
        if (ntotal > max_vector_size) {
            fprintf(stderr, "Error: ntotal (%zu) exceeds vector::max_size() (%zu)\n", 
                    ntotal, max_vector_size);
            throw std::runtime_error("ntotal exceeds vector max_size");
        }
        
        // Allocate and initialize locks in batches to limit peak memory usage.
        const size_t BATCH_SIZE = 100000;  // 100,000 locks per batch
        for (size_t i = 0; i < indexes.size(); ++i) {
            locks[i].reserve(ntotal);
            
            // Allocate and initialize locks in batches.
            for (size_t j = 0; j < ntotal; j += BATCH_SIZE) {
                size_t end = std::min(j + BATCH_SIZE, ntotal);
                size_t batch_size = end - j;
                
                // Allocate locks for this batch.
                locks[i].resize(end);
                
                // Initialize the locks for this batch.
                for (size_t k = j; k < end; ++k) {
                    omp_init_lock(&locks[i][k]);
                }
            }
        }
        double lock_init_time = (getmillisecs() - lock_init_start) / 1000.0;
        // Lock initialization logging is disabled.
        // if (verbose) {
        //     size_t total_locks = indexes.size() * ntotal;
        //     size_t lock_memory_mb = total_locks * sizeof(omp_lock_t) / (1024 * 1024);
        //     printf("Lock initialization: %.3f s for %zu locks (%zu indexes * %zu vectors, ~%zu MB)\n",
        //            lock_init_time, total_locks, indexes.size(), ntotal, lock_memory_mb);
        // }
    } catch (const std::length_error& e) {
        fprintf(stderr, "Error: Failed to allocate locks: %s\n", e.what());
        fprintf(stderr, "  ntotal = %zu, indexes.size() = %zu\n", ntotal, indexes.size());
        throw;
    } catch (const std::bad_alloc& e) {
        fprintf(stderr, "Error: Out of memory when allocating locks: %s\n", e.what());
        fprintf(stderr, "  ntotal = %zu, indexes.size() = %zu\n", ntotal, indexes.size());
        throw;
    }

    std::vector<int> hist;
    std::vector<storage_idx_t> order(n);
    {
        for (size_t i = 0; i < n; i++) {
            storage_idx_t pt_id = i + n0;
            int pt_level = indexes[0]->hnsw.levels[pt_id] - 1;
            while (pt_level >= hist.size()) {
                hist.push_back(0);
            }
            hist[pt_level]++;
        }
        std::vector<int> offsets(hist.size() + 1, 0);
        for (size_t i = 0; i < hist.size() - 1; i++) {
            offsets[i + 1] = offsets[i] + hist[i];
        }
        for (size_t i = 0; i < n; i++) {
            storage_idx_t pt_id = i + n0;
            int pt_level = indexes[0]->hnsw.levels[pt_id] - 1;
            order[offsets[pt_level]++] = pt_id;
        }
    }

    // Track progress with atomics to avoid mutex contention. Statistics use separate counters.
    std::atomic<size_t> memory_stats_current_bytes(0);
    std::atomic<size_t> memory_stats_peak_bytes(0);
    std::atomic<size_t> memory_stats_active_cache_count(0);
    
    // Report insertion progress at one-percent intervals.
    std::atomic<size_t> processed_vectors(0);  // Number of processed vectors
    size_t last_logged_percent = 0;  // Last percentage reported
    const double log_percent_interval = 1.0;  // Report each percentage point.
    
    // Read the perf record trigger settings from the environment only once.
    static const char* perf_start_trigger = std::getenv("PERF_START_TRIGGER");
    static const char* perf_stop_trigger = std::getenv("PERF_STOP_TRIGGER");
    static const char* perf_start_progress_str = std::getenv("PERF_START_PROGRESS");
    static const char* perf_end_progress_str = std::getenv("PERF_END_PROGRESS");
    static double perf_start_progress = perf_start_progress_str ? std::stod(perf_start_progress_str) : -1.0;
    static double perf_end_progress = perf_end_progress_str ? std::stod(perf_end_progress_str) : -1.0;
    static std::atomic<bool> perf_start_triggered(false);
    static std::atomic<bool> perf_stop_triggered(false);
    
    // Check and create trigger files safely across threads.
    auto check_perf_triggers = [&](size_t current_processed) {
        if (n == 0) return;
        double current_percent = (double)current_processed * 100.0 / n;
        
        // Check the start trigger.
        if (perf_start_trigger && perf_start_progress >= 0.0) {
            bool expected = false;
            if (current_percent >= perf_start_progress && 
                perf_start_triggered.compare_exchange_weak(expected, true)) {
                std::ofstream trigger_file(perf_start_trigger);
                if (trigger_file.is_open()) {
                    trigger_file << getpid() << "\n";
                    trigger_file.flush();
                    trigger_file.close();
                }
            }
        }
        
        // Check the stop trigger.
        if (perf_stop_trigger && perf_end_progress >= 0.0) {
            bool expected = false;
            if (current_percent >= perf_end_progress && 
                perf_stop_triggered.compare_exchange_weak(expected, true)) {
                std::ofstream trigger_file(perf_stop_trigger);
                if (trigger_file.is_open()) {
                    trigger_file << getpid() << "\n";
                    trigger_file.flush();
                    trigger_file.close();
                }
            }
        }
    };
    // Print the max_progress message only once.
    std::atomic<bool> max_progress_logged(false);
    
    // Use the same queue path for single-index and multi-index builds.
    // Let the main thread wait on an atomic count of pending tasks.
    std::atomic<size_t> pending_tasks(0);  // Pending tasks in both the producer and consumer queues

    // Pass pointers to avoid moving a million PerVectorCache hash maps.
    struct ProducerResult {
        std::unique_ptr<PerVectorCache> cache;  // Pass a pointer to avoid moving the entire hash map.
        size_t skipped_inserts;
        storage_idx_t pt_id;
        int level;
    };

    moodycamel::ConcurrentQueue<storage_idx_t> production_queue;
    moodycamel::ConcurrentQueue<ProducerResult> consumption_queue;
    std::vector<std::thread> worker_threads;
    std::atomic<bool> workers_done(false);
    std::atomic<size_t> scheduler_backlog(0);
    std::atomic<size_t> peak_scheduler_backlog(0);
    std::atomic<size_t> produced_tasks(0);
    std::atomic<size_t> consumed_tasks(0);
    std::atomic<size_t> window_throttles(0);
    std::atomic<size_t> empty_polls(0);
    std::atomic<uint64_t> worker_idle_time_us(0);
    std::atomic<uint64_t> barrier_wait_time_us(0);
    std::atomic<size_t> resident_cache_count(0);
    std::atomic<size_t> resident_cache_entries(0);
    std::atomic<size_t> peak_cache_count(0);
    std::atomic<size_t> peak_cache_entries(0);
    OperationTimingStats operation_timings;
    BuildTaskProfile profile;
    const char* count_path = fig13_march
            ? std::getenv("GARENA_FIG13_PRODUCER_COUNTS")
            : nullptr;
    Fig13Placement placement(fig13_march, num_threads);
    std::atomic<uint64_t> producer_distances{0};

    auto update_peak = [](std::atomic<size_t>& peak, size_t value) {
        size_t observed = peak.load(std::memory_order_relaxed);
        while (value > observed &&
               !peak.compare_exchange_weak(
                       observed, value, std::memory_order_relaxed)) {
        }
    };

    // Report the producer index configuration.
    if (verbose) {
        int M0 = indexes[0]->hnsw.nb_neighbors(0);
        // M is the neighbor count above level 0. If only level 0 exists, use M0.
        int M = indexes[0]->hnsw.cum_nneighbor_per_level.size() > 2 
                ? indexes[0]->hnsw.nb_neighbors(1) 
                : M0;
        printf("Producer index config: M=%d, efConstruction=%d, M0=%d\n", 
               M, indexes[0]->hnsw.efConstruction, M0);
    }

    for (int i = 0; i < num_threads; ++i) {
        worker_threads.emplace_back([&, i]() {
            Fig13Placement::Scope affinity(placement, i);
            uint64_t local_distances = 0;
            storage_idx_t pt_id;
            ProducerResult consumer_task;
            VisitedTable vt(ntotal);
            
            // Batch thread-local memory updates to reduce atomic operations.
            thread_local size_t thread_local_memory_delta = 0;  // Accumulated change in memory usage
            thread_local size_t local_update_count = 0;  // Local update count
            thread_local size_t local_cache_memory = 0;  // Thread-local cache memory total
            thread_local int empty_count = 0;  // Idle iterations for adaptive waiting
            const size_t BATCH_UPDATE_INTERVAL = 1000;  // Merge counters every 1,000 vectors.
            
            // Start each worker with fresh thread-local counters.
            thread_local_memory_delta = 0;
            local_update_count = 0;
            local_cache_memory = 0;
            empty_count = 0;

            while (!workers_done) {
                bool run_producer = false;
                bool run_consumer = false;
                bool reserved_producer_slot = false;

                if (fig13_march) {
                    // 6dff3d2d, March 17. Take ready consumers first, with
                    // no producer reservation window. Keep AE's completion
                    // barrier so each level finishes before the next starts.
                    run_consumer = indexes.size() > 1 &&
                            consumption_queue.try_dequeue(consumer_task);
                    run_producer = !run_consumer &&
                            production_queue.try_dequeue(pt_id);
                } else if (indexes.size() == 1) {
                    run_producer = production_queue.try_dequeue(pt_id);
                } else {
                    size_t backlog =
                            scheduler_backlog.load(std::memory_order_relaxed);
                    while (backlog < scheduler_window) {
                        if (scheduler_backlog.compare_exchange_weak(
                                    backlog,
                                    backlog + 1,
                                    std::memory_order_acq_rel,
                                    std::memory_order_relaxed)) {
                            reserved_producer_slot = true;
                            update_peak(peak_scheduler_backlog, backlog + 1);
                            break;
                        }
                    }
                    if (reserved_producer_slot) {
                        run_producer = production_queue.try_dequeue(pt_id);
                        if (!run_producer) {
                            scheduler_backlog.fetch_sub(
                                    1, std::memory_order_acq_rel);
                        }
                    } else {
                        window_throttles.fetch_add(
                                1, std::memory_order_relaxed);
                    }
                    if (!run_producer) {
                        run_consumer =
                                consumption_queue.try_dequeue(consumer_task);
                        if (run_consumer) {
                            scheduler_backlog.fetch_sub(
                                    1, std::memory_order_acq_rel);
                        }
                    }
                }

                if (run_consumer) {
                    empty_count = 0;  // Reset the idle counter after obtaining a task.
                    // Use a pointer to avoid moving the entire hash map.
                    PerVectorCache& cache = *consumer_task.cache;
                    const float* query_vec = x + (consumer_task.pt_id - n0) * d;
                    
                    // A single-index task is complete as soon as the producer finishes.
                    if (indexes.size() > 1) {
                        // Process the remaining indexes.
                        // Prefetch data likely to be accessed next.
                        for (size_t index_id = 1; index_id < indexes.size();
                             ++index_id) {
                            // Prefetch the index structures when available.
                            if (consumer_task.pt_id < ntotal - 1) {
                                __builtin_prefetch(&indexes[index_id]->hnsw.neighbors[0], 1, 3);
                                __builtin_prefetch(&locks[index_id][consumer_task.pt_id], 0, 3);
                            }
                            
                            InsertionSample sample(profile, consumer_task.pt_id);
                            auto original_dc = storage_distance_computer(
                                    indexes[index_id]->storage);
                            original_dc->set_query(query_vec);
                            CachedDistanceComputer cached_dc(
                                    original_dc, cache, true,
                                    sample.timers(analysis_mode ? &operation_timings : nullptr));

                            indexes[index_id]->hnsw.add_with_locks(
                                    cached_dc,
                                    consumer_task.level,
                                    consumer_task.pt_id,
                                    locks[index_id],
                                    vt,
                                    false);
                            vt.advance();
                            
                            // Update the shared cache hit counters safely.
                            if (collect_hit_stats) {
                                analysis_total_hits.fetch_add(cached_dc.stats.hits, std::memory_order_relaxed);
                                analysis_total_queries.fetch_add(cached_dc.stats.total, std::memory_order_relaxed);
                            }
                        }
                    }
                    
                    // Record cache sizes in analysis mode.
                    if (analysis_mode && consumer_task.pt_id >= n0 && consumer_task.pt_id < n0 + n) {
                        size_t vector_idx = consumer_task.pt_id - n0;
                        if (vector_idx < vector_cache_sizes.size()) {
                            vector_cache_sizes[vector_idx] = consumer_task.cache->size();
                        }
                    }
                    
                    // Count a vector after all indexes finish processing it.
                    processed_vectors++;
                    // Check perf triggers in worker threads to minimize delay.
                    check_perf_triggers(processed_vectors.load());
                    
                    // Track memory for progress reporting only.
                    if (enable_stats) {
                        thread_local_memory_delta += consumer_task.cache->size();  // Accumulate bytes to subtract.
                        local_update_count++;
                        
                        // Merge counters atomically every BATCH_UPDATE_INTERVAL vectors.
                        if (local_update_count >= BATCH_UPDATE_INTERVAL) {
                            // Subtract memory usage atomically.
                            size_t old_memory = memory_stats_current_bytes.load(std::memory_order_relaxed);
                            size_t new_memory = (old_memory >= thread_local_memory_delta) ? 
                                (old_memory - thread_local_memory_delta) : 0;
                            memory_stats_current_bytes.store(new_memory, std::memory_order_relaxed);
                            
                            // Update the active cache count.
                            size_t cache_count_delta = thread_local_memory_delta / BYTES_PER_CACHE_ENTRY;
                            size_t old_count = memory_stats_active_cache_count.load(std::memory_order_relaxed);
                            size_t new_count = (old_count >= cache_count_delta) ? 
                                (old_count - cache_count_delta) : 0;
                            memory_stats_active_cache_count.store(new_count, std::memory_order_relaxed);
                            
                            // Reset thread-local counters.
                            thread_local_memory_delta = 0;
                            local_update_count = 0;
                        }
                    }
                    const size_t cache_entries = consumer_task.cache->size();
                    resident_cache_entries.fetch_sub(
                            cache_entries, std::memory_order_relaxed);
                    resident_cache_count.fetch_sub(
                            1, std::memory_order_relaxed);
                    consumed_tasks.fetch_add(1, std::memory_order_relaxed);
                    pending_tasks.fetch_sub(1, std::memory_order_acq_rel);
                    // The unique_ptr releases cache storage automatically.
                }
                else if (run_producer) {
                    empty_count = 0;  // Reset the idle counter after obtaining a task.
                    
                    // Prefetch data likely to be accessed next.
                    if (pt_id < ntotal - 1) {
                        __builtin_prefetch(&indexes[0]->hnsw.neighbors[0], 1, 3);
                        __builtin_prefetch(&locks[0][pt_id], 0, 3);
                        __builtin_prefetch(x + ((pt_id + 1 - n0) * d), 0, 3);
                    }
                    
                    int level = indexes[0]->hnsw.levels[pt_id] - 1;
                    InsertionSample sample(profile, pt_id);
                    auto original_dc =
                            storage_distance_computer(indexes[0]->storage);
                    original_dc->set_query(x + (pt_id - n0) * d);
                    RecordingDistanceComputer rec_dc(
                            original_dc, cache_capacity, analysis_mode || count_path,
                            sample.timers(analysis_mode ? &operation_timings : nullptr));

                    indexes[0]->hnsw.add_with_locks(
                            rec_dc, level, pt_id, locks[0], vt, false);
                    if (count_path) {
                        local_distances += rec_dc.get_distance_compute_count();
                    }
                    vt.advance();

                    // Skip the consumer queue for a single index to avoid moving and enqueuing the cache.
                    if (indexes.size() == 1) {
                        // Update single-index counters directly.
                        processed_vectors++;
                        // Check perf triggers in worker threads to minimize delay.
                        check_perf_triggers(processed_vectors.load());
                        
                        // Record distance computations and cache sizes in analysis mode.
                        if (analysis_mode && pt_id >= n0 && pt_id < n0 + n) {
                            size_t vector_idx = pt_id - n0;
                            if (vector_idx < vector_distance_counts.size()) {
                                vector_distance_counts[vector_idx] = rec_dc.get_distance_compute_count();
                            }
                            if (vector_idx < vector_cache_sizes.size()) {
                                vector_cache_sizes[vector_idx] = rec_dc.cache.size();
                            }
                        }
                        
                        // Track memory for progress reporting only.
                        if (enable_stats) {
                            local_update_count++;
                            // Merge counters every BATCH_UPDATE_INTERVAL vectors.
                            if (local_update_count >= BATCH_UPDATE_INTERVAL) {
                                local_update_count = 0;
                            }
                        }
                        // Discard the cache without moving or enqueuing it.
                        pending_tasks.fetch_sub(1, std::memory_order_acq_rel);
                    } else {
                        // Enqueue the cache for reuse by the remaining indexes.
                        // Use a pointer to avoid moving the entire hash map.
                        size_t cache_size = rec_dc.cache.size();
                        auto cache_ptr = std::make_unique<PerVectorCache>(std::move(rec_dc.cache));
                        
                        // Include queued cache memory in the progress report.
                        if (enable_stats) {
                            // Accumulate changes locally and apply them in batches.
                            local_cache_memory += cache_size;
                            if (local_update_count >= BATCH_UPDATE_INTERVAL) {
                                // Add memory usage atomically.
                                memory_stats_current_bytes.fetch_add(local_cache_memory * BYTES_PER_CACHE_ENTRY, std::memory_order_relaxed);
                                // Update peak memory usage.
                                size_t current = memory_stats_current_bytes.load(std::memory_order_relaxed);
                                size_t peak = memory_stats_peak_bytes.load(std::memory_order_relaxed);
                                while (current > peak && !memory_stats_peak_bytes.compare_exchange_weak(peak, current, std::memory_order_relaxed)) {
                                    peak = memory_stats_peak_bytes.load(std::memory_order_relaxed);
                                }
                                // Update the active cache count.
                                size_t cache_count_delta = local_cache_memory / 20;  // Estimate
                                memory_stats_active_cache_count.fetch_add(cache_count_delta, std::memory_order_relaxed);
                                local_cache_memory = 0;
                            }
                        }

                        // Record distance computations and cache sizes for multiple indexes in analysis mode.
                        if (analysis_mode && pt_id >= n0 && pt_id < n0 + n) {
                            size_t vector_idx = pt_id - n0;
                            if (vector_idx < vector_distance_counts.size()) {
                                vector_distance_counts[vector_idx] = rec_dc.get_distance_compute_count();
                            }
                            if (vector_idx < vector_cache_sizes.size()) {
                                vector_cache_sizes[vector_idx] = cache_size;
                            }
                        }
                        
                        consumption_queue.enqueue(
                                {std::move(cache_ptr),
                                 rec_dc.get_skipped_inserts(),
                                 pt_id,
                                 level});
                        produced_tasks.fetch_add(1, std::memory_order_relaxed);
                        const size_t current_count =
                                resident_cache_count.fetch_add(
                                        1, std::memory_order_relaxed) +
                                1;
                        const size_t current_entries =
                                resident_cache_entries.fetch_add(
                                        cache_size,
                                        std::memory_order_relaxed) +
                                cache_size;
                        update_peak(peak_cache_count, current_count);
                        update_peak(peak_cache_entries, current_entries);
                    }
                } else {
                    empty_count++;
                    int sleep_us = std::min(10 * (1 << std::min(empty_count / 100, 3)), 100);
                    empty_polls.fetch_add(1, std::memory_order_relaxed);
                    const auto idle_begin = std::chrono::steady_clock::now();
                    std::this_thread::sleep_for(std::chrono::microseconds(sleep_us));
                    worker_idle_time_us.fetch_add(
                            static_cast<uint64_t>(
                                    std::chrono::duration_cast<
                                            std::chrono::microseconds>(
                                            std::chrono::steady_clock::now() -
                                            idle_begin)
                                            .count()),
                            std::memory_order_relaxed);
                }
            }
            
            if (count_path) {
                producer_distances.fetch_add(local_distances, std::memory_order_relaxed);
            }
            // Flush each worker's remaining memory counters atomically at exit for progress reporting.
            if (enable_stats) {
                if (local_update_count > 0 && thread_local_memory_delta > 0) {
                    // Subtract memory usage atomically.
                    size_t old_memory = memory_stats_current_bytes.load(std::memory_order_relaxed);
                    size_t new_memory = (old_memory >= thread_local_memory_delta) ? 
                        (old_memory - thread_local_memory_delta) : 0;
                    memory_stats_current_bytes.store(new_memory, std::memory_order_relaxed);
                }
                // Merge the remaining cache memory counters.
                if (local_cache_memory > 0) {
                    memory_stats_current_bytes.fetch_add(local_cache_memory * 20, std::memory_order_relaxed);
                    size_t current = memory_stats_current_bytes.load(std::memory_order_relaxed);
                    size_t peak = memory_stats_peak_bytes.load(std::memory_order_relaxed);
                    while (current > peak && !memory_stats_peak_bytes.compare_exchange_weak(peak, current, std::memory_order_relaxed)) {
                        peak = memory_stats_peak_bytes.load(std::memory_order_relaxed);
                    }
                    size_t cache_count_delta = local_cache_memory / 20;
                    memory_stats_active_cache_count.fetch_add(cache_count_delta, std::memory_order_relaxed);
                }
            }
        });
    }

    int i1 = n;
    for (int level = max_level; level >= 0; --level) {
        int i0 = i1 - hist[level];
        // Per-level processing messages are disabled.
        // if (verbose) {
        //     printf("Processing level %d with %d points\n", level, i1 - i0);
        // }

        if (i0 >= i1) {
            i1 = i0;
            continue;
        }

        long total_points_in_level = i1 - i0;
        for (int i = i0; i < i1; ++i) {
            production_queue.enqueue(order[i]);
            pending_tasks.fetch_add(1, std::memory_order_release);  // Synchronize the producer enqueue and pending task increment.
        }

        // Wait for all tasks in the current level to be processed
        // Adapt the wait time to reduce polling.
        // Use exponential backoff from 50 to 500 microseconds.
        int wait_count = 0;
        const auto barrier_begin = std::chrono::steady_clock::now();
        while (pending_tasks.load(std::memory_order_acquire) > 0) {
            int sleep_us = std::min(50 * (1 << std::min(wait_count / 50, 3)), 500);
            std::this_thread::sleep_for(std::chrono::microseconds(sleep_us));
            wait_count++;
            // Check whether progress has reached the limit.
            size_t current_processed = processed_vectors.load();
            double current_percent = (double)current_processed * 100.0 / n;
            
            // The main thread also checks perf triggers as a fallback.
            check_perf_triggers(current_processed);
            
            // Stop early at the progress limit.
            if (current_percent >= max_progress) {
                workers_done.store(true, std::memory_order_relaxed);  // Signal all workers to stop.
                // The one-time max_progress message is disabled.
                // bool expected = false;
                // if (verbose && max_progress_logged.compare_exchange_weak(expected, true, std::memory_order_relaxed)) {
                //     printf("  Reached max_progress %.1f%%, stopping build early.\n", max_progress);
                //     fflush(stdout);
                // }
                break;  // Leave the wait loop and end this level early.
            }
            
            // Report insertion progress at one-percent intervals.
            if (verbose) {
                size_t current_percent_int = (size_t)current_percent;
                
                // Report each percentage point only on datasets with at least 100 million vectors.
                bool should_log = (n >= 100000000) && 
                                  ((current_percent_int >= last_logged_percent + log_percent_interval) ||
                                   (current_percent_int >= 100 && last_logged_percent < 100));
                
                if (should_log) {
                    last_logged_percent = current_percent_int;
                }
                
                if (should_log) {
                    // Report progress without statistics.
                    double elapsed_time = (getmillisecs() - t0) / 1000.0;  // Elapsed seconds
                    double estimated_remaining = 0.0;
                    if (current_percent > 0.1) {  // Avoid division by zero.
                        double estimated_total = (elapsed_time * 100.0) / current_percent;  // Estimated total time
                        estimated_remaining = estimated_total - elapsed_time;  // Estimated time remaining
                    }
                    // Include timestamps in progress reports for datasets with at least 100 million vectors.
                    std::string timestamp = get_current_timestamp();
                    printf("[%s] Level %d, Progress: %.1f%% (%zu/%zu vectors), P-Queue: %ld, C-Queue: %ld. "
                           "Time: %.1f s (elapsed), %.1f s (remaining, est.)\n",
                           timestamp.c_str(),
                           level,
                           current_percent,
                           current_processed,
                           n,
                           (long)production_queue.size_approx(),
                           (long)consumption_queue.size_approx(),
                           elapsed_time,
                           estimated_remaining);
                }
            }
        }
        barrier_wait_time_us.fetch_add(
                static_cast<uint64_t>(
                        std::chrono::duration_cast<std::chrono::microseconds>(
                                std::chrono::steady_clock::now() -
                                barrier_begin)
                                .count()),
                std::memory_order_relaxed);
        // Suppress extra blank lines.
        // if (verbose) {
        //     printf("\n");
        // }

        // Report timing without statistics at the end of the level.
        if (verbose) {
            double elapsed_time = (getmillisecs() - t0) / 1000.0;  // Elapsed seconds
            printf("  Finished level %d. Time: %.1f s\n", level, elapsed_time);
        }
        
        // Reset current memory usage at the end of the window and retain the peak.
        // This assumes caches are released after each level.
        memory_stats_current_bytes.store(0, std::memory_order_relaxed);
        memory_stats_active_cache_count.store(0, std::memory_order_relaxed);

        i1 = i0;
    }

    workers_done = true;
    for (auto& t : worker_threads) {
        t.join();
    }

    // Drain the queues to release any unprocessed tasks and their caches.
    // This prevents retained allocations across repeated calls.
    ProducerResult dummy_result;
    while (consumption_queue.try_dequeue(dummy_result)) {
        // The unique_ptr releases cache storage automatically.
    }
    storage_idx_t dummy_id;
    while (production_queue.try_dequeue(dummy_id)) {
        // Drain the producer queue.
    }

    for (size_t i = 0; i < indexes.size(); ++i) {
        for (size_t j = 0; j < ntotal; ++j) {
            omp_destroy_lock(&locks[i][j]);
        }
    }


    double build_time_ms = getmillisecs() - t0;

    // Stop hit ratio logger and flush the final sample.
    if (logger_thread.joinable()) {
        logger_stop.store(true, std::memory_order_relaxed);
        logger_thread.join();
        append_hit_ratio_sample(std::chrono::steady_clock::now());
    }
    
    // The index build message already reports completion.
    // if (verbose) {
    //     printf("Done in %.3f ms\n", build_time_ms);
    // }
    // Print the final summary. Only analysis_mode reports statistics.
    if (verbose) {
        double build_time_sec = (getmillisecs() - t0) / 1000.0;
        printf("\n=== Build Summary ===\n");
        printf("Dataset size: %zu vectors\n", n);
        printf("Number of indexes: %zu\n", indexes.size());
        printf("Build threads: %d\n", num_threads);
        printf("Total build time: %.3f s\n", build_time_sec);
    }

    placement.check();
    profile.save();
    if (count_path) {
        std::ofstream counts;
        counts.exceptions(std::ios::badbit | std::ios::failbit);
        counts.open(count_path);
        counts << producer_distances.load() << '\n';
        counts.close();
    }
    // Populate output stats if provided (always, regardless of analysis_mode)
    {
        size_t total_hits = analysis_total_hits.load(std::memory_order_relaxed);
        size_t total_queries = analysis_total_queries.load(std::memory_order_relaxed);
        if (out_stats) {
            out_stats->total_build_time_ms = build_time_ms;
            out_stats->total_cache_hits = total_hits;
            out_stats->total_cache_queries = total_queries;
            out_stats->peak_scheduler_backlog =
                    peak_scheduler_backlog.load(std::memory_order_relaxed);
            out_stats->produced_tasks =
                    produced_tasks.load(std::memory_order_relaxed);
            out_stats->consumed_tasks =
                    consumed_tasks.load(std::memory_order_relaxed);
            out_stats->window_throttles =
                    window_throttles.load(std::memory_order_relaxed);
            out_stats->empty_polls =
                    empty_polls.load(std::memory_order_relaxed);
            out_stats->worker_idle_time_ms =
                    worker_idle_time_us.load(std::memory_order_relaxed) / 1000.0;
            out_stats->barrier_wait_time_ms =
                    barrier_wait_time_us.load(std::memory_order_relaxed) /
                    1000.0;
            out_stats->peak_cache_count =
                    peak_cache_count.load(std::memory_order_relaxed);
            out_stats->peak_cache_entries =
                    peak_cache_entries.load(std::memory_order_relaxed);
            out_stats->distance_compute_time_ms =
                    operation_timings.distance_ns.load(std::memory_order_relaxed) / 1e6;
            out_stats->cache_read_time_ms =
                    operation_timings.cache_read_ns.load(std::memory_order_relaxed) / 1e6;
            out_stats->cache_write_time_ms =
                    operation_timings.cache_write_ns.load(std::memory_order_relaxed) / 1e6;
            if (total_queries > 0) {
                out_stats->cache_hit_ratio = (double)total_hits / total_queries;
            }
        }
    }

    // Report summary statistics in analysis mode.
    if (analysis_mode) {
            // Report distance computation counts.
            if (!vector_distance_counts.empty()) {
                size_t total_computes = 0;
                size_t max_computes = 0;
                size_t min_computes = SIZE_MAX;
                for (size_t count : vector_distance_counts) {
                    total_computes += count;
                    if (count > max_computes) max_computes = count;
                    if (count < min_computes) min_computes = count;
                }
                double avg_computes = (double)total_computes / vector_distance_counts.size();
                printf("\nDistance compute statistics:\n");
                printf("  Total vectors: %zu\n", vector_distance_counts.size());
                printf("  Total distance computes: %zu\n", total_computes);
                printf("  Average computes per vector: %.2f\n", avg_computes);
                printf("  Min computes per vector: %zu\n", min_computes);
                printf("  Max computes per vector: %zu\n", max_computes);
            }

            // Report cache hit rates.
            size_t total_hits = analysis_total_hits.load(std::memory_order_relaxed);
            size_t total_queries = analysis_total_queries.load(std::memory_order_relaxed);

            if (total_queries > 0) {
                double cache_hit_rate = (double)total_hits * 100.0 / total_queries;
                printf("\nCache hit rate statistics:\n");
                printf("  Total cache hits: %zu\n", total_hits);
                printf("  Total cache queries: %zu\n", total_queries);
                printf("  Cache hit rate: %.2f%%\n", cache_hit_rate);
            }
            
            // Report cache sizes.
            if (!vector_cache_sizes.empty()) {
                size_t total_cache_size = 0;
                size_t max_cache_size = 0;
                size_t min_cache_size = SIZE_MAX;
                for (size_t size : vector_cache_sizes) {
                    total_cache_size += size;
                    if (size > max_cache_size) max_cache_size = size;
                    if (size < min_cache_size) min_cache_size = size;
                }
                double avg_cache_size = (double)total_cache_size / vector_cache_sizes.size();
                printf("\nCache size statistics:\n");
                printf("  Total vectors: %zu\n", vector_cache_sizes.size());
                printf("  Total cache entries: %zu\n", total_cache_size);
                printf("  Average cache size per vector: %.2f\n", avg_cache_size);
                printf("  Min cache size per vector: %zu\n", min_cache_size);
                printf("  Max cache size per vector: %zu\n", max_cache_size);
            }
    }
}

} // namespace faiss
