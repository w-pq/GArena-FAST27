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
#include <random>
#include <mutex>
#include <atomic>
#include <chrono>

#include <faiss/impl/ProducerConsumerDistanceComputer.h>
#include <faiss/impl/AuxIndexStructures.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/utils/random.h>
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
void hnsw_add_vertices_privateCache_based(
        std::vector<IndexHNSW*>& indexes,
        size_t n0,
        size_t n,
        const float* x,
        bool verbose,
        int num_threads,
        size_t cache_capacity,
        bool analysis_mode,
        double max_progress,
        bool enable_stats,
        BuildStats* out_stats) {
    // Overlap analysis has been removed.
    if (n == 0) {
        return;
    }

    size_t d = indexes[0]->d;
    size_t ntotal = n0 + n;
    double t0 = getmillisecs();
    // Print the max_progress message only once.
    std::atomic<bool> max_progress_logged(false);

    // Build function logging is disabled.
    // if (verbose) {
    //     printf("hnsw_add_vertices_privateCache_based: adding %zd elements with %d threads\n",
    //            n,
    //            num_threads);
    // }

    // Prepare levels for all indexes, assuming they are the same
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

    // Report the first index as the reference producer. All private-cache indexes follow the same build path.
    if (verbose) {
        int M0 = indexes[0]->hnsw.nb_neighbors(0);
        // M is the neighbor count above level 0. If only level 0 exists, use M0.
        int M = indexes[0]->hnsw.cum_nneighbor_per_level.size() > 2 
                ? indexes[0]->hnsw.nb_neighbors(1) 
                : M0;
        printf("Producer index config: M=%d, efConstruction=%d, M0=%d\n", 
               M, indexes[0]->hnsw.efConstruction, M0);
    }

    // Prepare locks for all indexes
    std::vector<std::vector<omp_lock_t>> locks(indexes.size());
    for (size_t i = 0; i < indexes.size(); ++i) {
        locks[i].resize(ntotal);
        for (size_t j = 0; j < ntotal; ++j) {
            omp_init_lock(&locks[i][j]);
        }
    }

    // Bucket sort points by level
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

    // Only analysis_mode collects statistics.
    
    // Statistics collection has been removed.
    
    // Report insertion progress at one-percent intervals.
    std::atomic<size_t> processed_vectors(0);  // Atomic count of vectors processed in parallel
    std::atomic<size_t> last_logged_percent(0);  // Track the last reported percentage atomically.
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

    { // perform add
        RandomGenerator rng2(789);
        int i1 = n;

        for (int pt_level = max_level; pt_level >= 0; pt_level--) {
            int i0 = i1 - hist[pt_level];

            if (verbose) {
                // Per-level logging is disabled.
                // printf("Adding %d elements at level %d\n", i1 - i0, pt_level);
            }

            // random permutation to get rid of dataset order bias
            for (int j = i0; j < i1; j++)
                std::swap(order[j], order[j + rng2.rand_int(i1 - j)]);

            bool interrupt = false;

#pragma omp parallel if (i1 > i0 + 100) num_threads(num_threads)
            {
                VisitedTable vt(ntotal);

#pragma omp for schedule(dynamic, 100)
                for (int i = i0; i < i1; i++) {
                    if (interrupt)
                        continue;

                    storage_idx_t pt_id = order[i];

                    // 1. Build index 0 and record cache
                    auto original_dc =
                            storage_distance_computer(indexes[0]->storage);
                    original_dc->set_query(x + (pt_id - n0) * d);
                    RecordingDistanceComputer rec_dc(
                            original_dc, cache_capacity);

                    indexes[0]->hnsw.add_with_locks(
                            rec_dc, pt_level, pt_id, locks[0], vt, false);

                    // 2. Build remaining M-1 indexes using the cache
                    for (size_t index_id = 1; index_id < indexes.size();
                         ++index_id) {
                        vt.advance(); // Reset visited table for the next call
                        auto subsequent_dc = storage_distance_computer(
                                indexes[index_id]->storage);
                        subsequent_dc->set_query(x + (pt_id - n0) * d);
                        CachedDistanceComputer cached_dc(
                                subsequent_dc, rec_dc.cache, false);  // Disable statistics.

                        indexes[index_id]->hnsw.add_with_locks(
                                cached_dc,
                                pt_level,
                                pt_id,
                                locks[index_id],
                                vt,
                                false);
                    }
                    
                    // Count a vector after all indexes finish processing it.
                    size_t current_processed = processed_vectors.fetch_add(1) + 1;
                    
                    // Check whether progress has reached the limit.
                    double current_percent = (double)current_processed * 100.0 / n;
                    
                    // Let all threads check the perf triggers so recording starts and stops promptly.
                    check_perf_triggers(current_processed);
                    
                    if (current_percent >= max_progress) {
                        interrupt = true;  // Signal an early exit.
                    }
                    
                    // Report each percentage point on datasets with at least 100 million vectors.
                    if (n >= 100000000 && (i % 1000 == 0 || i == i1 - 1)) {  // Check once every 1,000 vectors to limit overhead.
                        double current_percent = (double)current_processed * 100.0 / n;
                        size_t current_percent_int = (size_t)current_percent;
                        size_t last_logged = last_logged_percent.load();
                        
                        // Check whether another percentage point has elapsed.
                        bool should_log = (current_percent_int >= last_logged + log_percent_interval) ||
                                          (current_percent_int >= 100 && last_logged < 100);
                        
                        if (should_log) {
                            size_t expected = last_logged;
                            if (last_logged_percent.compare_exchange_weak(expected, current_percent_int, std::memory_order_relaxed)) {
                                // Only the thread that updates the atomic value prints the progress message.
                                double elapsed_time = (getmillisecs() - t0) / 1000.0;
                                double estimated_remaining = 0.0;
                                if (current_percent > 0.1) {
                                    double estimated_total = (elapsed_time * 100.0) / current_percent;
                                    estimated_remaining = estimated_total - elapsed_time;
                                }
                                
                                // Report progress without statistics.
                                std::string timestamp = get_current_timestamp();
                                printf("[%s] Progress: %.1f%% (%zu/%zu vectors). "
                                       "Time: %.1f s (elapsed), %.1f s (remaining, est.)\n",
                                       timestamp.c_str(),
                                       current_percent,
                                       current_processed,
                                       n,
                                       elapsed_time,
                                       estimated_remaining);
                                fflush(stdout);
                            }
                        }
                    }

                    if (InterruptCallback::is_interrupted()) {
                        interrupt = true;
                    }
                }

                // Statistics collection has been removed.
            }

            // Check whether progress has reached the limit.
            double current_percent = (double)processed_vectors.load() * 100.0 / n;
            
            // Check whether to create perf trigger files.
            if (perf_start_trigger && perf_start_progress >= 0.0) {
                bool expected = false;
                if (current_percent >= perf_start_progress && 
                    perf_start_triggered.compare_exchange_weak(expected, true)) {
                    // Create the start trigger file.
                    std::ofstream trigger_file(perf_start_trigger);
                    if (trigger_file.is_open()) {
                        trigger_file << getpid() << "\n";
                        trigger_file.flush();
                        trigger_file.close();
                    }
                }
            }
            
            if (perf_stop_trigger && perf_end_progress >= 0.0) {
                bool expected = false;
                if (current_percent >= perf_end_progress && 
                    perf_stop_triggered.compare_exchange_weak(expected, true)) {
                    // Create the stop trigger file.
                    std::ofstream trigger_file(perf_stop_trigger);
                    if (trigger_file.is_open()) {
                        trigger_file << getpid() << "\n";
                        trigger_file.flush();
                        trigger_file.close();
                    }
                }
            }
            
            if (current_percent >= max_progress) {
                // The one-time max_progress message is disabled.
                // bool expected = false;
                // if (verbose && max_progress_logged.compare_exchange_weak(expected, true, std::memory_order_relaxed)) {
                //     printf("  Reached max_progress %.1f%%, stopping build early.\n", max_progress);
                //     fflush(stdout);
                // }
                break;  // Exit the level loop early.
            }
            
            if (interrupt) {
                FAISS_THROW_MSG("computation interrupted");
            }
            
            // Report private-cache statistics and progress at the end of the level.
            // Report progress on datasets with at least 100 million vectors even when verbose is false.
            if (verbose || n >= 100000000) {
                size_t current_percent_int = (size_t)current_percent;
                size_t last_logged = last_logged_percent.load();
                
                // Report each percentage point and always report the last level.
                // Always report each percentage point on datasets with at least 100 million vectors.
                bool should_log = (n >= 100000000) && 
                                  ((current_percent_int >= last_logged + log_percent_interval) ||
                                   (current_percent_int >= 100 && last_logged < 100)) ||
                                  (pt_level == 0);  // Always report the last level.
                
                if (should_log) {
                    size_t expected = last_logged;
                    if (last_logged_percent.compare_exchange_weak(expected, current_percent_int, std::memory_order_relaxed)) {
                        double elapsed_time = (getmillisecs() - t0) / 1000.0;  // Elapsed seconds
                        double estimated_remaining = 0.0;
                        if (current_percent > 0.1) {  // Avoid division by zero.
                            double estimated_total = (elapsed_time * 100.0) / current_percent;  // Estimated total time
                            estimated_remaining = estimated_total - elapsed_time;  // Estimated time remaining
                        }
                        
                        // Report progress without statistics.
                        std::string timestamp = get_current_timestamp();
                        printf("[%s] Finished level %d, Progress: %.1f%% (%zu/%zu vectors). "
                               "Time: %.1f s (elapsed), %.1f s (remaining, est.)\n",
                               timestamp.c_str(),
                               pt_level,
                               current_percent,
                               processed_vectors.load(),
                               n,
                               elapsed_time,
                               estimated_remaining);
                        fflush(stdout);
                    }
                }
            }
            
            // Statistics collection has been removed.
            
            i1 = i0;
        }
    }

    // Overlap analysis has been removed.

    for (size_t i = 0; i < indexes.size(); ++i) {
        for (size_t j = 0; j < ntotal; ++j) {
            omp_destroy_lock(&locks[i][j]);
        }
    }

    // The index build message already reports completion.
    // if (verbose) {
    //     printf("Done in %.3f ms\n", getmillisecs() - t0);
    // }
    // Only analysis_mode reports statistics.
    if (verbose) {
        double build_time_sec = (getmillisecs() - t0) / 1000.0;
    if (out_stats) { out_stats->total_build_time_ms = build_time_sec * 1000.0; }
        printf("\n=== Build Summary ===\n");
        printf("Dataset size: %zu vectors\n", n);
        printf("Number of indexes: %zu\n", indexes.size());
        printf("Build threads: %d\n", num_threads);
        printf("Total build time: %.3f s\n", build_time_sec);
    }
}

} // namespace faiss
