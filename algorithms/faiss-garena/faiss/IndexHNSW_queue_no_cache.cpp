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

#include "faiss/concurrentqueue.h"

#include <faiss/impl/ProducerConsumerDistanceComputer.h>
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
void hnsw_add_vertices_queue_no_cache(
        std::vector<IndexHNSW*>& indexes,
        size_t n0,
        size_t n,
        const float* x,
        bool verbose,
        int num_threads,
        bool analysis_mode,
        bool enable_stats,
        double max_progress,
        BuildStats* out_stats) {
    if (n == 0) {
        return;
    }

    size_t d = indexes[0]->d;
    size_t ntotal = n0 + n;
    double t0 = getmillisecs();
    OperationTimingStats operation_timings;

    // Build function logging is disabled.
    // if (verbose) {
    //     printf("hnsw_add_vertices_queue_no_cache: adding %zd elements with %d threads (unified pool, no cache)\n",
    //            n,
    //            num_threads);
    // }

    int max_level = indexes[0]->hnsw.prepare_level_tab(n, false);
    for (size_t i = 1; i < indexes.size(); ++i) {
        indexes[i]->hnsw.levels = indexes[0]->hnsw.levels;
        indexes[i]->hnsw.offsets = indexes[0]->hnsw.offsets;
        size_t max_neighbors_size = indexes[0]->hnsw.neighbors.size();
        if (!indexes[i]->hnsw.offsets.empty()) {
            size_t last_offset = indexes[i]->hnsw.offsets.back();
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

    // Allocate locks.
    std::vector<std::vector<omp_lock_t>> locks;
    double lock_init_start = getmillisecs();
    try {
        locks.resize(indexes.size());
        const size_t BATCH_SIZE = 100000;
        for (size_t i = 0; i < indexes.size(); ++i) {
            locks[i].reserve(ntotal);
            for (size_t j = 0; j < ntotal; j += BATCH_SIZE) {
                size_t end = std::min(j + BATCH_SIZE, ntotal);
                locks[i].resize(end);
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

    // Control log output.
    std::atomic<size_t> processed_vectors(0);
    size_t last_logged_percent = 0;
    const double log_percent_interval = 1.0;
    std::atomic<bool> max_progress_logged(false);
    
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
    
    // Producer-consumer queue without caching
    std::atomic<size_t> pending_tasks(0);
    
    // Each task holds only the vector ID and level.
    struct SimpleTask {
        storage_idx_t pt_id;
        int level;
    };

    moodycamel::ConcurrentQueue<storage_idx_t> production_queue;
    moodycamel::ConcurrentQueue<SimpleTask> consumption_queue;
    std::vector<std::thread> worker_threads;
    std::atomic<bool> workers_done(false);

    for (int i = 0; i < num_threads; ++i) {
        worker_threads.emplace_back([&]() {
            storage_idx_t pt_id;
            SimpleTask consumer_task;
            VisitedTable vt(ntotal);
            thread_local int empty_count = 0;

            while (!workers_done) {
                // Priority 1. Process the remaining indexes without a cache.
                if (indexes.size() > 1 && consumption_queue.try_dequeue(consumer_task)) {
                    pending_tasks.fetch_sub(1, std::memory_order_acq_rel);
                    empty_count = 0;
                    const float* query_vec = x + (consumer_task.pt_id - n0) * d;
                    
                    // Compute distances independently for each remaining index.
                    for (size_t index_id = 1; index_id < indexes.size(); ++index_id) {
                        DistanceComputer* raw_dc = storage_distance_computer(indexes[index_id]->storage);
                        std::unique_ptr<DistanceComputer> original_dc = analysis_mode
                                ? std::make_unique<TimedDistanceComputer>(raw_dc, &operation_timings)
                                : std::unique_ptr<DistanceComputer>(raw_dc);
                        original_dc->set_query(query_vec);
                        
                        indexes[index_id]->hnsw.add_with_locks(
                                *original_dc,
                                consumer_task.level,
                                consumer_task.pt_id,
                                locks[index_id],
                                vt,
                                false);
                        vt.advance();
                    }
                    processed_vectors++;
                    // Check perf triggers in worker threads to minimize delay.
                    check_perf_triggers(processed_vectors.load());
                }
                // Priority 2. Process the first index.
                else if (production_queue.try_dequeue(pt_id)) {
                    pending_tasks.fetch_sub(1, std::memory_order_acq_rel);
                    empty_count = 0;
                    int level = indexes[0]->hnsw.levels[pt_id] - 1;
                    DistanceComputer* raw_dc = storage_distance_computer(indexes[0]->storage);
                    std::unique_ptr<DistanceComputer> original_dc = analysis_mode
                            ? std::make_unique<TimedDistanceComputer>(raw_dc, &operation_timings)
                            : std::unique_ptr<DistanceComputer>(raw_dc);
                    original_dc->set_query(x + (pt_id - n0) * d);

                    indexes[0]->hnsw.add_with_locks(
                            *original_dc, level, pt_id, locks[0], vt, false);
                    vt.advance();

                    // Enqueue the task for consumers when building multiple indexes.
                    if (indexes.size() > 1) {
                        consumption_queue.enqueue({pt_id, level});
                        pending_tasks.fetch_add(1, std::memory_order_acq_rel);
                    } else {
                        processed_vectors++;
                        // Check perf triggers in worker threads to minimize delay.
                        check_perf_triggers(processed_vectors.load());
                    }
                } else {
                    empty_count++;
                    int sleep_us = std::min(10 * (1 << std::min(empty_count / 100, 3)), 100);
                    std::this_thread::sleep_for(std::chrono::microseconds(sleep_us));
                }
            }
        });
    }

    // The main thread queues vector IDs in level order.
    for (int level = max_level; level >= 0; level--) {
        int i0 = (level == 0) ? 0 : hist[level - 1];
        int i1 = (level == 0) ? n : hist[level];
        
        if (i0 >= i1) {
            i1 = i0;
            continue;
        }

        for (int i = i0; i < i1; ++i) {
            production_queue.enqueue(order[i]);
            pending_tasks.fetch_add(1, std::memory_order_release);
        }

        // Wait for all tasks in this level to finish.
        int wait_count = 0;
        while (pending_tasks.load(std::memory_order_acquire) > 0) {
            int sleep_us = std::min(50 * (1 << std::min(wait_count / 50, 3)), 500);
            std::this_thread::sleep_for(std::chrono::microseconds(sleep_us));
            wait_count++;
            
            size_t current_processed = processed_vectors.load();
            double current_percent = (double)current_processed * 100.0 / n;
            
            // The main thread also checks perf triggers as a fallback.
            check_perf_triggers(current_processed);
            
            if (current_percent >= max_progress) {
                workers_done.store(true, std::memory_order_relaxed);
                bool expected = false;
                if (verbose && max_progress_logged.compare_exchange_weak(expected, true, std::memory_order_relaxed)) {
                    printf("  Reached max_progress %.1f%%, stopping build early.\n", max_progress);
                    fflush(stdout);
                }
                break;
            }
            
            // Report progress on datasets with at least 100 million vectors even when verbose is false.
            if (verbose || n >= 100000000) {
                size_t current_percent_int = (size_t)current_percent;
                // Report progress only for datasets with at least 100 million vectors.
                bool should_log = (n >= 100000000) &&
                                  ((current_percent_int >= last_logged_percent + log_percent_interval) ||
                                   (current_percent_int >= 100 && last_logged_percent < 100));
                
                if (should_log) {
                    last_logged_percent = current_percent_int;
                    double elapsed_time = (getmillisecs() - t0) / 1000.0;
                    double estimated_remaining = 0.0;
                    if (current_percent > 0.1) {
                        double estimated_total = (elapsed_time * 100.0) / current_percent;
                        estimated_remaining = estimated_total - elapsed_time;
                    }
                        // Report progress on datasets with at least 100 million vectors.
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
                    fflush(stdout);
                }
            }
        }
    }

    // Stop all worker threads.
    workers_done.store(true, std::memory_order_relaxed);
    for (auto& t : worker_threads) {
        t.join();
    }

    // Drain the queues to release any pending tasks.
    // This prevents retained allocations across repeated calls.
    SimpleTask dummy_task;
    while (consumption_queue.try_dequeue(dummy_task)) {
        // Drain the consumer queue.
    }
    storage_idx_t dummy_id;
    while (production_queue.try_dequeue(dummy_id)) {
        // Drain the producer queue.
    }

    // Release the locks.
    for (size_t i = 0; i < indexes.size(); ++i) {
        for (size_t j = 0; j < ntotal; ++j) {
            omp_destroy_lock(&locks[i][j]);
        }
    }

    double build_time_ms = getmillisecs() - t0;
    if (out_stats) {
        out_stats->total_build_time_ms = build_time_ms;
        out_stats->distance_compute_time_ms =
                operation_timings.distance_ns.load(std::memory_order_relaxed) / 1e6;
    }
    double build_time_sec = build_time_ms / 1000.0;
    
    // Completion and performance summary messages are disabled.
    if (verbose) {
        // printf("Done in %.3f ms\n", build_time_ms);
        // printf("\n=== Performance Summary (queue_no_cache) ===\n");
        // printf("Dataset size: %zu vectors\n", n);
        // printf("Number of indexes: %zu\n", indexes.size());
        // printf("Build threads: %d\n", num_threads);
        // size_t total_locks = indexes.size() * ntotal;
        // size_t lock_memory_mb = total_locks * sizeof(omp_lock_t) / (1024 * 1024);
        // printf("Lock arrays: %zu locks (~%zu MB)\n", total_locks, lock_memory_mb);
        // printf("Total build time: %.3f s\n", build_time_sec);
        // printf("========================================\n\n");
    }
}

} // namespace faiss
