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
#include <atomic>
#include <chrono>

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

void hnsw_add_vertices(
        IndexHNSW& index_hnsw,
        size_t n0,
        size_t n,
        const float* x,
        bool verbose,
        bool preset_levels,
        double max_progress) {
    size_t d = index_hnsw.d;
    HNSW& hnsw = index_hnsw.hnsw;
    size_t ntotal = n0 + n;
    double t0 = getmillisecs();
    
    // Build function logging is disabled.
    // if (verbose) {
    //     printf("hnsw add vertices: adding %zd elements on top of %zd "
    //            "(preset_levels=%d)\n",
    //            n,
    //            n0,
    //            int(preset_levels));
    // }

    if (n == 0) {
        return;
    }

    int max_level = hnsw.prepare_level_tab(n, preset_levels);

    // Per-level logging is disabled.
    // if (verbose) {
    //     printf("  max_level = %d\n", max_level);
    // }

    std::vector<omp_lock_t> locks(ntotal);
    for (int i = 0; i < ntotal; i++)
        omp_init_lock(&locks[i]);

    // add vectors from highest to lowest level
    std::vector<int> hist;
    std::vector<int> order(n);

    { // make buckets with vectors of the same level
        // build histogram
        for (int i = 0; i < n; i++) {
            storage_idx_t pt_id = i + n0;
            int pt_level = hnsw.levels[pt_id] - 1;
            while (pt_level >= hist.size())
                hist.push_back(0);
            hist[pt_level]++;
        }

        // accumulate
        std::vector<int> offsets(hist.size() + 1, 0);
        for (int i = 0; i < hist.size() - 1; i++) {
            offsets[i + 1] = offsets[i] + hist[i];
        }

        // bucket sort
        for (int i = 0; i < n; i++) {
            storage_idx_t pt_id = i + n0;
            int pt_level = hnsw.levels[pt_id] - 1;
            order[offsets[pt_level]++] = pt_id;
        }
    }

    idx_t check_period = InterruptCallback::get_period_hint(
            max_level * index_hnsw.d * hnsw.efConstruction);

    { // perform add
        RandomGenerator rng2(789);
        int i1 = n;

        // Report insertion progress at one-percent intervals.
        std::atomic<size_t> processed_vectors(0);  // Vectors processed across all levels
        std::atomic<size_t> last_logged_percent(0);  // Use an atomic value to track the last percentage printed.
        std::atomic<int64_t> last_logged_time_ms(0);  // Time of the last progress message in milliseconds since t0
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

        for (int pt_level = hist.size() - 1;
             pt_level >= int(!index_hnsw.init_level0);
             pt_level--) {
            int i0 = i1 - hist[pt_level];

            if (verbose) {
                // Per-level logging is disabled.
                // printf("Adding %d elements at level %d\n", i1 - i0, pt_level);
            }

            // random permutation to get rid of dataset order bias
            for (int j = i0; j < i1; j++)
                std::swap(order[j], order[j + rng2.rand_int(i1 - j)]);

            bool interrupt = false;
            // Stop early when progress reaches max_progress.
            std::atomic<bool> should_stop(false);
            // Print the max_progress message only once.
            std::atomic<bool> max_progress_logged(false);
            
#pragma omp parallel if (i1 > i0 + 100)
            {
                VisitedTable vt(ntotal);
                std::unique_ptr<DistanceComputer> dis(
                        storage_distance_computer(index_hnsw.storage));
                size_t counter = 0;
                size_t local_processed = 0;  // Count locally to reduce atomic operations.

#pragma omp for schedule(static)
                for (int i = i0; i < i1; i++) {
                    storage_idx_t pt_id = order[i];

                    dis->set_query(x + (pt_id - n0) * d);

                    if (interrupt || should_stop.load())
                        continue;

                    hnsw.add_with_locks(
                            *dis,
                            pt_level,
                            pt_id,
                            locks,
                            vt,
                            index_hnsw.keep_max_size_level0 && (pt_level == 0));

                    local_processed++;
                    
                    // Check every 1,000 vectors and at the last vector.
                    // Check the stop flag more frequently for a prompt exit.
                    if (local_processed >= 1000 || i == i1 - 1 || should_stop.load()) {
                        size_t current_processed = processed_vectors.fetch_add(local_processed) + local_processed;
                        local_processed = 0;
                        
                        // Only the main thread reports each percentage point.
                        if (omp_get_thread_num() == 0) {
                            double current_percent = (double)current_processed * 100.0 / n;
                            
                            // Check whether to create perf trigger files.
                            check_perf_triggers(current_processed);
                            
                            // Check max_progress now so workers can stop before the level ends.
                            if (current_percent >= max_progress) {
                                should_stop.store(true, std::memory_order_relaxed);  // Signal all threads to stop early.
                                // The one-time max_progress message is disabled.
                                // bool expected = false;
                                // if (verbose && max_progress_logged.compare_exchange_weak(expected, true, std::memory_order_relaxed)) {
                                //     printf("  Reached max_progress %.1f%%, stopping build early.\n", max_progress);
                                //     fflush(stdout);
                                // }
                            }
                            
                            // Report progress on datasets with at least 100 million vectors even when verbose is false.
                            if (verbose || n >= 100000000) {
                                size_t current_percent_int = (size_t)current_percent;
                                size_t last_logged = last_logged_percent.load();

                                bool should_log = (n >= 100000000) &&
                                                  ((current_percent_int >= last_logged + log_percent_interval) ||
                                                   (current_percent_int >= 100 && last_logged < 100));

                                if (should_log) {
                                    size_t expected_pct = last_logged;
                                    if (last_logged_percent.compare_exchange_weak(expected_pct, current_percent_int)) {
                                        double elapsed_time = (getmillisecs() - t0) / 1000.0;
                                        double estimated_remaining = 0.0;
                                        if (current_percent > 0.1) {
                                            estimated_remaining = elapsed_time * (100.0 / current_percent - 1.0);
                                        }
                                        // Time spent on this percentage point
                                        int64_t now_ms = (int64_t)(getmillisecs() - t0);
                                        int64_t prev_ms = last_logged_time_ms.exchange(now_ms);
                                        double interval_s = (now_ms - prev_ms) / 1000.0;

                                        std::string timestamp = get_current_timestamp();
                                        printf("[%s] Progress: %3zu%% (%zu/%zu vectors), "
                                               "elapsed: %.1f s, last 1%%: %.1f s, remaining: %.1f s (est.)\n",
                                               timestamp.c_str(),
                                               current_percent_int,
                                               current_processed,
                                               n,
                                               elapsed_time,
                                               interval_s,
                                               estimated_remaining);
                                        fflush(stdout);
                                    }
                                }
                            }
                        }
                    }
                    
                    if (counter % check_period == 0 &&
                        InterruptCallback::is_interrupted()) {
                        interrupt = true;
                    }
                    counter++;
                }
                
                // Flush the remaining local count.
                if (local_processed > 0) {
                    processed_vectors.fetch_add(local_processed);
                }
            }

            // Check max_progress at the end of the level.
            // Check the stop flag set in the parallel loop first.
            if (should_stop.load(std::memory_order_relaxed)) {
                // The one-time max_progress message is disabled.
                // bool expected = false;
                // if (verbose && max_progress_logged.compare_exchange_weak(expected, true, std::memory_order_relaxed)) {
                //     printf("  Reached max_progress %.1f%%, stopping build early.\n", max_progress);
                //     fflush(stdout);
                // }
                break;  // Exit the level loop early.
            }
            
            // Recheck progress.
            size_t current_processed = processed_vectors.load();
            double current_percent = (double)current_processed * 100.0 / n;
            if (current_percent >= max_progress) {
                should_stop.store(true, std::memory_order_relaxed);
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
            
            // The final progress message for levels ending below 100% is disabled.
            // if (verbose) {
            //     size_t last_logged = last_logged_percent.load();
            //     if (current_processed >= n && last_logged < 100) {
            //         size_t expected = last_logged;
            //         if (last_logged_percent.compare_exchange_weak(expected, 100)) {
            //             double elapsed_time = (getmillisecs() - t0) / 1000.0;  // Elapsed seconds
            //             printf("  Level %d, Progress: 100.0%% (%zu/%zu vectors), Time: %.1f s\n",
            //                    pt_level,
            //                    n,
            //                    n,
            //                    elapsed_time);
            //             fflush(stdout);
            //         }
            //     }
            // }
            
            i1 = i0;
        }
    }
    // The index build message already reports completion.
    // if (verbose) {
    //     printf("Done in %.3f ms\n", getmillisecs() - t0);
    // }
 
    for (int i = 0; i < ntotal; i++) {
        omp_destroy_lock(&locks[i]);
    }
}

// Allocate locks and levels once, then insert vectors in batches.
// Batched construction
//   - Call prepare_level_tab once to assign levels to all n vectors with the usual distribution.
//   - Allocate ntotal locks once to avoid quadratic initialization across batches.
//   - Each OpenMP thread reuses a VisitedTable sized for ntotal.
//   - Batch only storage->add to reduce peak memory usage.
//   - A nonpositive batch_size processes all vectors in one pass.
void hnsw_add_vertices_batched(
        IndexHNSW& index_hnsw,
        size_t n0,
        size_t n,
        const float* x,
        bool verbose,
        int batch_size,
        double max_progress) {
    if (n == 0) {
        return;
    }

    size_t d = index_hnsw.d;
    HNSW& hnsw = index_hnsw.hnsw;
    size_t ntotal = n0 + n;
    double t0 = getmillisecs();

    // 1. Allocate levels and neighbor offsets for all n vectors at once.
    //    This preserves the upper-level distribution of a single-pass build.
    int max_level = hnsw.prepare_level_tab(n, false);

    // 2. Initialize ntotal locks once.
    std::vector<omp_lock_t> locks(ntotal);
    for (size_t i = 0; i < ntotal; i++) {
        omp_init_lock(&locks[i]);
    }

    // Group vectors by level for insertion, as in hnsw_add_vertices.
    std::vector<int> hist;
    std::vector<int> order(n);
    {
        for (size_t i = 0; i < n; i++) {
            storage_idx_t pt_id = i + n0;
            int pt_level = hnsw.levels[pt_id] - 1;
            while (pt_level >= (int)hist.size())
                hist.push_back(0);
            hist[pt_level]++;
        }
        std::vector<int> offsets_local(hist.size() + 1, 0);
        for (size_t i = 0; i < hist.size() - 1; i++) {
            offsets_local[i + 1] = offsets_local[i] + hist[i];
        }
        for (size_t i = 0; i < n; i++) {
            storage_idx_t pt_id = i + n0;
            int pt_level = hnsw.levels[pt_id] - 1;
            order[offsets_local[pt_level]++] = pt_id;
        }
    }

    idx_t check_period = InterruptCallback::get_period_hint(
            max_level * index_hnsw.d * hnsw.efConstruction);

    std::atomic<size_t> processed_vectors(0);
    std::atomic<size_t> last_logged_percent(0);
    std::atomic<int64_t> last_logged_time_ms(0);
    const double log_percent_interval = 1.0;

    {
        RandomGenerator rng2(789);
        int i1 = n;

        for (int pt_level = (int)hist.size() - 1;
             pt_level >= int(!index_hnsw.init_level0);
             pt_level--) {
            int i0 = i1 - hist[pt_level];

            // Shuffle the vectors within this level to remove input order bias.
            for (int j = i0; j < i1; j++) {
                std::swap(order[j], order[j + rng2.rand_int(i1 - j)]);
            }

            std::atomic<bool> should_stop(false);
            bool interrupt = false;

            // Limit the range of vectors for this level according to max_progress.
            size_t target_vectors = (size_t)((max_progress / 100.0) * n);
            int effective_i1 = i1;
            // Process the level in batches of batch_size vectors.
            int level_batch = (batch_size > 0) ? batch_size : (i1 - i0);

            for (int bi = i0; bi < effective_i1 && !should_stop.load(); bi += level_batch) {
                int bend = std::min(bi + level_batch, effective_i1);

#pragma omp parallel if (bend > bi + 100)
                {
                    // 3. Reuse one VisitedTable of size ntotal per thread across batches.
                    VisitedTable vt(ntotal);
                    std::unique_ptr<DistanceComputer> dis(
                            storage_distance_computer(index_hnsw.storage));
                    size_t local_processed = 0;
                    size_t counter = 0;

#pragma omp for schedule(static)
                    for (int i = bi; i < bend; i++) {
                        storage_idx_t pt_id = order[i];

                        dis->set_query(x + (pt_id - n0) * d);

                        if (interrupt || should_stop.load()) {
                            continue;
                        }

                        hnsw.add_with_locks(
                                *dis,
                                pt_level,
                                pt_id,
                                locks,
                                vt,
                                index_hnsw.keep_max_size_level0 && (pt_level == 0));

                        local_processed++;

                        if (local_processed >= 1000 || i == bend - 1) {
                            size_t current_processed =
                                    processed_vectors.fetch_add(local_processed) +
                                    local_processed;
                            local_processed = 0;

                            if (omp_get_thread_num() == 0) {
                                double current_percent =
                                        (double)current_processed * 100.0 / n;

                                if (current_percent >= max_progress) {
                                    should_stop.store(
                                            true, std::memory_order_relaxed);
                                }

                                if (verbose || n >= 100000000) {
                                    size_t cp_int = (size_t)current_percent;
                                    size_t last_logged =
                                            last_logged_percent.load();
                                    bool should_log =
                                            (n >= 100000000) &&
                                            ((cp_int >= last_logged +
                                              log_percent_interval) ||
                                             (cp_int >= 100 && last_logged < 100));
                                    if (should_log) {
                                        size_t expected = last_logged;
                                        if (last_logged_percent.compare_exchange_weak(
                                                    expected, cp_int)) {
                                            double elapsed =
                                                    (getmillisecs() - t0) / 1000.0;
                                            double remaining = 0.0;
                                            if (current_percent > 0.1) {
                                                remaining = elapsed *
                                                        (100.0 / current_percent - 1.0);
                                            }
                                            int64_t now_ms = (int64_t)(getmillisecs() - t0);
                                            int64_t prev_ms = last_logged_time_ms.exchange(now_ms);
                                            double interval_s = (now_ms - prev_ms) / 1000.0;

                                            std::string ts = get_current_timestamp();
                                            printf("[%s] Progress: %3zu%% (%zu/%zu vectors), "
                                                   "elapsed: %.1f s, last 1%%: %.1f s, remaining: %.1f s (est.)\n",
                                                   ts.c_str(),
                                                   cp_int,
                                                   current_processed,
                                                   n,
                                                   elapsed,
                                                   interval_s,
                                                   remaining);
                                            fflush(stdout);
                                        }
                                    }
                                }
                            }
                        }

                        if (counter % check_period == 0 &&
                            InterruptCallback::is_interrupted()) {
                            interrupt = true;
                        }
                        counter++;
                    }

                    if (local_processed > 0) {
                        processed_vectors.fetch_add(local_processed);
                    }
                } // omp parallel

                if (interrupt) {
                    FAISS_THROW_MSG("computation interrupted");
                }
            } // batch loop

            if (should_stop.load(std::memory_order_relaxed)) {
                break;
            }

            i1 = i0;
        }
    }

    for (size_t i = 0; i < ntotal; i++) {
        omp_destroy_lock(&locks[i]);
    }
}

} // namespace faiss
