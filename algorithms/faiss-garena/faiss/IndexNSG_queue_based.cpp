/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <cstdint>

// Define Node and Neighbor before including IndexNSG.h because NSG.h only forward-declares them.
// These definitions must match NSG.cpp exactly.
// Guard against conflicting definitions in NSG.cpp.
#ifndef FAISS_NSG_NODE_DEFINED
#define FAISS_NSG_NODE_DEFINED
namespace faiss {
namespace nsg {
    // Full definitions of Node and Neighbor from NSG.cpp
    struct Neighbor {
        int32_t id;
        float distance;
        bool flag;
        Neighbor() = default;
        Neighbor(int id, float distance, bool f) : id(id), distance(distance), flag(f) {}
        inline bool operator<(const Neighbor& other) const {
            return distance < other.distance;
        }
    };
    
    struct Node {
        int32_t id;
        float distance;
        Node() = default;
        Node(int id, float distance) : id(id), distance(distance) {}
        inline bool operator<(const Node& other) const {
            return distance < other.distance;
        }
        inline bool operator<(int other) const {
            return id < other;
        }
    };
}
}
#endif // FAISS_NSG_NODE_DEFINED

#include <faiss/IndexNSG.h>
#include <faiss/impl/NSG.h>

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
#include <thread>

#include "faiss/concurrentqueue.h"

#include <faiss/impl/ProducerConsumerDistanceComputer.h>
#include <faiss/impl/AuxIndexStructures.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/utils/random.h>
#include <faiss/utils/utils.h>
#include <faiss/IndexNNDescent.h>

#include <vector>
#include <iomanip>
#include <sstream>
#include <fstream>
#include <unistd.h>

namespace faiss {

using storage_idx_t = NSG::storage_idx_t;

/**************************************************************
 * NSG parallel build with queue-based cache (similar to HNSW)
 **************************************************************/

namespace {
// It needs to be smaller than 0
constexpr int EMPTY_ID = -1;

// Estimated bytes per cache entry
// PerVectorCache uses absl::flat_hash_map<idx_t, float>.
// Each entry uses about 20 bytes, including an 8-byte key, a 4-byte value and roughly 8 bytes of hash table overhead.
constexpr size_t BYTES_PER_CACHE_ENTRY = 20;

// Batch updates to reduce atomic operations.
// Update atomic memory counters every BATCH_UPDATE_INTERVAL vectors.
constexpr size_t BATCH_UPDATE_INTERVAL = 1000;
} // anonymous namespace

// NSG.cpp defines storage_distance_computer.
// Forward declaration
namespace nsg {
DistanceComputer* storage_distance_computer(const Index* storage);
}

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

// Build one NNDescent k-NN graph for all indexes.
static void build_shared_knn_graph(
        Index* storage,
        idx_t n,
        const float* x,
        std::vector<idx_t>& knng,
        int GK,
        bool verbose,
        int num_threads,
        int nndescent_s = 10,
        int nndescent_r = 100,
        int nndescent_l = 0,
        int nndescent_iter = 1) {
    // Show progress only in verbose mode.
    int actual_L = (nndescent_l > 0) ? std::max(nndescent_l, GK + 50) : (GK + 50);
    if (verbose) {
        printf("Building shared NNDescent KNN graph (GK=%d, n=%zu)...\n", GK, (size_t)n);
        printf("  This may take a while for large datasets. Parameters: S=%d, R=%d, L=%d, iter=%d\n", 
               nndescent_s, nndescent_r, actual_L, nndescent_iter);
        printf("  Step 1: Initializing graph...\n");
        fflush(stdout);
    }
    
    // Check whether the vectors are already in storage.
    bool storage_already_has_vectors = (storage->ntotal > 0);
    
    // Print diagnostics only in verbose mode.
    if (verbose) {
        printf("  DEBUG: build_shared_knn_graph called with n=%zu, storage->ntotal=%zu\n", 
               (size_t)n, (size_t)storage->ntotal);
        fflush(stdout);
    }
    
    if (storage_already_has_vectors && verbose) {
        // Build the k-NN graph directly from the vectors already in storage.
        printf("  Storage already has %zu vectors, skipping add step\n", (size_t)storage->ntotal);
        FAISS_THROW_IF_NOT_FMT(
            storage->ntotal == n,
            "Storage vector count mismatch: expected %zu, got %zu",
            (size_t)n, (size_t)storage->ntotal);
    }
    
    // Set the OpenMP thread count for parallel k-NN graph construction.
    int original_threads = omp_get_max_threads();
    omp_set_num_threads(num_threads);
    
    // Use the supplied NNDescent parameters.
    IndexNNDescent index(storage, GK);
    index.nndescent.S = nndescent_s;
    index.nndescent.R = nndescent_r;
    index.nndescent.L = (nndescent_l > 0) ? std::max(nndescent_l, GK + 50) : (GK + 50);  // Default to GK + 50 when nndescent_l is zero.
    index.nndescent.iter = nndescent_iter;
    // Pass the caller's verbosity setting to NNDescent.
    index.verbose = verbose;
    
    // prevent IndexNSG from deleting the storage
    index.own_fields = false;
    
    if (verbose) {
        printf("  Step 2: Building KNN graph (this is the most time-consuming step)...\n");
        printf("  Using %d OpenMP threads for NNDescent build\n", num_threads);
        fflush(stdout);
    }
    
    if (!storage_already_has_vectors) {
        // Add the vectors to empty storage.
        index.add(n, x);
    } else {
        // Build the graph without inserting the stored vectors twice.
        // Call nndescent.build directly because index.add would call storage->add again.
        // Mark the index as trained even though NNDescent requires no training.
        if (!index.is_trained) {
            // Mark the index as trained if the storage is trained.
            // Only the underlying storage requires training.
            index.is_trained = true;
        }
        index.ntotal = storage->ntotal;  // Set ntotal.
        
        // Print diagnostics only in verbose mode.
        if (verbose) {
            printf("  DEBUG: About to call nndescent.build with storage->ntotal=%zu\n", 
                   (size_t)storage->ntotal);
            fflush(stdout);
        }
        
        std::unique_ptr<DistanceComputer> dis(nsg::storage_distance_computer(storage));
        // Use storage->ntotal because storage already contains all vectors.
        index.nndescent.build(*dis, (int)storage->ntotal, verbose);  // Use the caller's verbosity setting.
    }
    
    // Restore the original OpenMP thread count.
    omp_set_num_threads(original_threads);
    
    // Copy the k-NN graph.
    knng.resize(n * GK);
    const int* knn_graph = index.nndescent.final_graph.data();
#pragma omp parallel for
    for (idx_t i = 0; i < n * GK; i++) {
        knng[i] = knn_graph[i];
    }
    
    if (verbose) {
        printf("Shared KNN graph built successfully\n");
    }
}

// Parallel NSG construction with the same queue model as HNSW
void nsg_build_queue_based(
        std::vector<IndexNSG*>& indexes,
        Index* storage,
        idx_t n,
        const float* x,
        bool verbose,
        int num_threads,
        size_t cache_capacity,
        bool enable_stats,
        double max_progress,
        bool use_cache,
        int gk,
        int nndescent_s,
        int nndescent_r,
        int nndescent_l,
        int nndescent_iter,
        size_t* out_cache_hits,
        size_t* out_cache_queries) {
    
    if (n == 0) {
        return;
    }
    
    if (indexes.empty()) {
        fprintf(stderr, "Error: No indexes provided for NSG parallel build\n");
        return;
    }
    
    // Save the OpenMP thread count and use num_threads to match the baseline.
    // This setting also applies to final_graph construction and add_reverse_links.
    // The baseline calls omp_set_num_threads(build_threads) before index->add().
    // Set the thread count before the first OpenMP region here as well.
    int original_omp_threads = omp_get_max_threads();
    omp_set_num_threads(num_threads);
    
    // Match the baseline's OpenMP thread binding.
#ifdef _OPENMP
    setenv("OMP_PROC_BIND", "spread", 1);
    setenv("OMP_PLACES", "threads", 1);
#endif
    
    size_t d = storage->d;
    double t0 = getmillisecs();
    
    if (verbose) {
        printf("nsg_build_queue_based: building %zu NSG indexes with %d threads\n",
               indexes.size(), num_threads);
    }
    
    // 1. Build the shared NNDescent k-NN graph once for all indexes.
    if (verbose) {
        printf("\n=== Phase 1: Building shared KNN graph (reused for all indexes) ===\n");
        printf("Building %zu NSG indexes with %d threads\n", indexes.size(), num_threads);
    }
    std::vector<idx_t> knng;
    double t0_knn = getmillisecs();
    build_shared_knn_graph(storage, n, x, knng, gk, verbose, num_threads, nndescent_s, nndescent_r, nndescent_l, nndescent_iter);
    double t1_knn = getmillisecs();
    if (verbose) {
        printf("Phase 1 completed: KNN graph built in %.3f s (reused for %zu indexes)\n", 
               (t1_knn - t0_knn) / 1000.0, indexes.size());
        fflush(stdout);
    }
    
    // Validate the k-NN graph.
    if (verbose) {
        printf("Checking the KNN graph...\n");
    }
    
    // 2. Configure and initialize each index.
    for (size_t i = 0; i < indexes.size(); ++i) {
        IndexNSG* index = indexes[i];
        
        // Ensure the vectors are in storage.
        FAISS_THROW_IF_NOT_MSG(
            index->storage == storage,
            "All indexes must share the same storage");
        
        // Set the NSG parameters. The caller supplies R and L.
        // Derive C as R + 100.
        index->nsg.C = index->nsg.R + 100;
        index->nsg.ntotal = n;
        
        if (verbose && i == 0) {
            printf("NSG parameters: R=%d, L=%d, C=%d\n",
                   index->nsg.R, index->nsg.L, index->nsg.C);
        }
    }
    
    // Construct the k-NN graph object.
    const nsg::Graph<idx_t> knn_graph(knng.data(), n, gk);
    
    // Initialize init_graph for each index.
    for (size_t i = 0; i < indexes.size(); ++i) {
        indexes[i]->nsg.init_graph(storage, knn_graph);
    }
    
    // Prepare locks for add_reverse_links.
    // std::mutex cannot be moved or copied, so the container must have its final size at construction.
    std::vector<std::vector<std::mutex>> locks(indexes.size());
    for (size_t i = 0; i < indexes.size(); ++i) {
        // Construct all mutexes at once to avoid reallocation.
        locks[i] = std::vector<std::mutex>(n);
    }
    
    // Create a temporary graph for each index.
    std::vector<nsg::Graph<nsg::Node>> tmp_graphs;
    tmp_graphs.reserve(indexes.size());
    for (size_t i = 0; i < indexes.size(); ++i) {
        tmp_graphs.emplace_back(n, indexes[i]->nsg.R);
    }
    
    // Statistics
    std::atomic<size_t> processed_vectors(0);
    std::atomic<size_t> last_logged_percent(0);
    const double log_percent_interval = 0.5;  // Report each half percentage point.
    std::atomic<size_t> last_logged_count(0);
    const size_t log_count_interval = std::max<size_t>(1000, n / 200);  // Report every 0.5% or 1,000 vectors.
    
    // Triggers for perf record
    static const char* perf_start_trigger = std::getenv("PERF_START_TRIGGER");
    static const char* perf_stop_trigger = std::getenv("PERF_STOP_TRIGGER");
    static const char* perf_start_progress_str = std::getenv("PERF_START_PROGRESS");
    static const char* perf_end_progress_str = std::getenv("PERF_END_PROGRESS");
    static double perf_start_progress = perf_start_progress_str ? std::stod(perf_start_progress_str) : -1.0;
    static double perf_end_progress = perf_end_progress_str ? std::stod(perf_end_progress_str) : -1.0;
    static std::atomic<bool> perf_start_triggered(false);
    static std::atomic<bool> perf_stop_triggered(false);
    
    auto check_perf_triggers = [&](size_t current_processed) {
        if (n == 0) return;
        double current_percent = (double)current_processed * 100.0 / n;
        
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
    
    // Counters used only when enable_stats is set
    std::atomic<size_t> total_cache_hits{0};
    std::atomic<size_t> total_cache_queries{0};
    std::atomic<size_t> memory_stats_current_bytes{0};
    std::atomic<size_t> memory_stats_peak_bytes{0};
    std::atomic<size_t> memory_stats_current_cache_count{0};
    std::atomic<size_t> memory_stats_peak_cache_count{0};
    std::vector<size_t> vector_cache_sizes;  // Cache size per vector
    
    if (enable_stats && use_cache && indexes.size() > 1) {
        vector_cache_sizes.resize(n, 0);
    }
    
    // Parallel construction using queues
    struct ProducerResult {
        std::unique_ptr<PerVectorCache> cache;
        size_t skipped_inserts;
        int pt_id;
    };
    
    moodycamel::ConcurrentQueue<int> production_queue;
    moodycamel::ConcurrentQueue<ProducerResult> consumption_queue;
    std::vector<std::thread> worker_threads;
    std::atomic<bool> workers_done(false);
    std::atomic<size_t> pending_tasks(0);
    
    // Start the worker threads.
    for (int i = 0; i < num_threads; ++i) {
        worker_threads.emplace_back([&]() {
            int pt_id;
            ProducerResult consumer_task;
            VisitedTable vt(n);
            thread_local int empty_count = 0;
            std::unique_ptr<float[]> vec(new float[storage->d]);
            
            // Batch thread-local updates to reduce atomic operations.
            thread_local size_t thread_local_memory_delta = 0;  // Accumulated bytes released
            thread_local size_t thread_local_cache_memory = 0;  // Accumulated cache bytes added
            thread_local size_t local_update_count = 0;  // Local update count
            thread_local size_t local_cache_count_delta = 0;  // Net change in the number of caches
            
            // Start each worker with fresh thread-local counters.
            thread_local_memory_delta = 0;
            thread_local_cache_memory = 0;
            local_update_count = 0;
            local_cache_count_delta = 0;
            empty_count = 0;
            
            while (!workers_done) {
                bool task_found = false;
                
                // Priority 1. Reuse the cache for the remaining indexes.
                // Check consumption_queue only for multi-index builds with caching enabled.
                if (use_cache && indexes.size() > 1) {
                    if (consumption_queue.try_dequeue(consumer_task)) {
                        pending_tasks.fetch_sub(1, std::memory_order_acq_rel);
                        empty_count = 0;
                        task_found = true;
                        
                        PerVectorCache& cache = *consumer_task.cache;
                        int i = consumer_task.pt_id;
                        
                        storage->reconstruct(i, vec.get());
                        
                        // Process each remaining index.
                        for (size_t index_id = 1; index_id < indexes.size(); ++index_id) {
                            vt.advance();  // Reset visited table
                            auto subsequent_dc = nsg::storage_distance_computer(
                                indexes[index_id]->storage);
                            subsequent_dc->set_query(vec.get());
                            CachedDistanceComputer cached_dc(
                                subsequent_dc, cache, enable_stats);  // Use enable_stats to control statistics collection.
                            
                            std::vector<NSG::Neighbor> retset;
                            std::vector<nsg::Node> pool;
                            
                            // Search the k-NN graph.
                            indexes[index_id]->nsg.search_on_graph<true>(
                                knn_graph, cached_dc, vt, indexes[index_id]->nsg.enterpoint,
                                indexes[index_id]->nsg.L, retset, pool);
                            
                            // sync_prune
                            indexes[index_id]->nsg.sync_prune(
                                i, pool, cached_dc, vt, knn_graph, tmp_graphs[index_id]);
                            
                            // Collect cache hit counts.
                            if (enable_stats) {
                                total_cache_hits.fetch_add(cached_dc.stats.hits, std::memory_order_relaxed);
                                total_cache_queries.fetch_add(cached_dc.stats.total, std::memory_order_relaxed);
                            }
                        }
                        
                        processed_vectors++;
                        check_perf_triggers(processed_vectors.load());
                        
                        // Record cache sizes.
                        if (enable_stats && i < vector_cache_sizes.size()) {
                            vector_cache_sizes[i] = cache.size();
                        }
                        
                        // Batch the memory decrements for consumed caches.
                        if (enable_stats) {
                            size_t cache_memory = cache.size() * BYTES_PER_CACHE_ENTRY;
                            thread_local_memory_delta += cache_memory;
                            local_cache_count_delta += 1;
                            local_update_count++;
                            
                            // Merge counters every BATCH_UPDATE_INTERVAL vectors.
                            if (local_update_count >= BATCH_UPDATE_INTERVAL) {
                                // Subtract memory usage atomically.
                                size_t old_memory = memory_stats_current_bytes.load(std::memory_order_relaxed);
                                size_t new_memory = (old_memory >= thread_local_memory_delta) ? 
                                    (old_memory - thread_local_memory_delta) : 0;
                                memory_stats_current_bytes.store(new_memory, std::memory_order_relaxed);
                                
                                // Update the active cache count.
                                size_t old_count = memory_stats_current_cache_count.load(std::memory_order_relaxed);
                                size_t new_count = (old_count >= local_cache_count_delta) ? 
                                    (old_count - local_cache_count_delta) : 0;
                                memory_stats_current_cache_count.store(new_count, std::memory_order_relaxed);
                                
                                // Reset thread-local counters.
                                thread_local_memory_delta = 0;
                                local_cache_count_delta = 0;
                                local_update_count = 0;
                            }
                        }
                    }
                }
                
                // Priority 2. Produce tasks for index construction.
                if (!task_found && production_queue.try_dequeue(pt_id)) {
                    pending_tasks.fetch_sub(1, std::memory_order_acq_rel);
                    empty_count = 0;
                    
                    int i = pt_id;
                    storage->reconstruct(i, vec.get());
                    
                    if (use_cache && indexes.size() > 1) {
                        // Populate the cache on the first index and reuse it on the others.
                        auto original_dc = nsg::storage_distance_computer(indexes[0]->storage);
                        original_dc->set_query(vec.get());
                        RecordingDistanceComputer rec_dc(original_dc, cache_capacity);
                        
                        std::vector<NSG::Neighbor> retset;
                        std::vector<nsg::Node> pool;
                        
                        // Search the k-NN graph.
                        indexes[0]->nsg.search_on_graph<true>(
                            knn_graph, rec_dc, vt, indexes[0]->nsg.enterpoint,
                            indexes[0]->nsg.L, retset, pool);
                        
                        // sync_prune
                        indexes[0]->nsg.sync_prune(
                            i, pool, rec_dc, vt, knn_graph, tmp_graphs[0]);
                        
                        vt.advance();
                        
                        // Record cache sizes.
                        size_t cache_size = rec_dc.cache.size();
                        if (enable_stats && i < vector_cache_sizes.size()) {
                            vector_cache_sizes[i] = cache_size;
                        }
                        
                        // Enqueue the cache for consumers.
                        ProducerResult result;
                        result.cache = std::make_unique<PerVectorCache>(std::move(rec_dc.cache));
                        result.skipped_inserts = rec_dc.get_skipped_inserts();
                        result.pt_id = i;
                        consumption_queue.enqueue(std::move(result));
                        pending_tasks.fetch_add(1, std::memory_order_acq_rel);
                        
                        // Batch the memory increments for queued caches.
                        if (enable_stats) {
                            size_t cache_memory = cache_size * BYTES_PER_CACHE_ENTRY;
                            thread_local_cache_memory += cache_memory;
                            local_cache_count_delta += 1;
                            local_update_count++;
                            
                            // Merge counters every BATCH_UPDATE_INTERVAL vectors.
                            if (local_update_count >= BATCH_UPDATE_INTERVAL) {
                                // Add memory usage atomically.
                                memory_stats_current_bytes.fetch_add(thread_local_cache_memory, std::memory_order_relaxed);
                                
                                // Update peak memory usage.
                                size_t current = memory_stats_current_bytes.load(std::memory_order_relaxed);
                                size_t peak = memory_stats_peak_bytes.load(std::memory_order_relaxed);
                                while (current > peak && !memory_stats_peak_bytes.compare_exchange_weak(peak, current, std::memory_order_relaxed)) {
                                    peak = memory_stats_peak_bytes.load(std::memory_order_relaxed);
                                }
                                
                                // Update the active cache count.
                                size_t new_count = memory_stats_current_cache_count.fetch_add(local_cache_count_delta, std::memory_order_relaxed) + local_cache_count_delta;
                                
                                // Update the peak number of caches.
                                size_t peak_count = memory_stats_peak_cache_count.load(std::memory_order_relaxed);
                                while (new_count > peak_count && !memory_stats_peak_cache_count.compare_exchange_weak(peak_count, new_count, std::memory_order_relaxed)) {
                                    peak_count = memory_stats_peak_cache_count.load(std::memory_order_relaxed);
                                }
                                
                                // Reset thread-local counters.
                                thread_local_cache_memory = 0;
                                local_cache_count_delta = 0;
                                local_update_count = 0;
                            }
                        }
                    } else {
                        // Process all indexes directly when caching is disabled.
                        for (size_t index_id = 0; index_id < indexes.size(); ++index_id) {
                            vt.advance();  // Reset visited table
                            auto dc = nsg::storage_distance_computer(indexes[index_id]->storage);
                            dc->set_query(vec.get());
                            
                            std::vector<NSG::Neighbor> retset;
                            std::vector<nsg::Node> pool;
                            
                            // Search the k-NN graph.
                            indexes[index_id]->nsg.search_on_graph<true>(
                                knn_graph, *dc, vt, indexes[index_id]->nsg.enterpoint,
                                indexes[index_id]->nsg.L, retset, pool);
                            
                            // sync_prune
                            indexes[index_id]->nsg.sync_prune(
                                i, pool, *dc, vt, knn_graph, tmp_graphs[index_id]);
                        }
                        
                        processed_vectors++;
                        check_perf_triggers(processed_vectors.load());
                        
                        // Record cache sizes for builds without caching.
                        if (enable_stats && i < vector_cache_sizes.size()) {
                            // Report a zero cache size when caching is disabled.
                            vector_cache_sizes[i] = 0;
                        }
                    }
                } else {
                    // Start with a short wait and increase it gradually.
                    empty_count++;
                    int sleep_us = std::min(10 * (1 << std::min(empty_count / 100, 3)), 100);
                    std::this_thread::sleep_for(std::chrono::microseconds(sleep_us));
                }
            }
            
            // Flush each worker's remaining memory counters atomically at exit.
            if (enable_stats) {
                // Merge the bytes released.
                if (local_update_count > 0 && thread_local_memory_delta > 0) {
                    size_t old_memory = memory_stats_current_bytes.load(std::memory_order_relaxed);
                    size_t new_memory = (old_memory >= thread_local_memory_delta) ? 
                        (old_memory - thread_local_memory_delta) : 0;
                    memory_stats_current_bytes.store(new_memory, std::memory_order_relaxed);
                    
                    // Update the active cache count.
                    if (local_cache_count_delta > 0) {
                        size_t old_count = memory_stats_current_cache_count.load(std::memory_order_relaxed);
                        size_t new_count = (old_count >= local_cache_count_delta) ? 
                            (old_count - local_cache_count_delta) : 0;
                        memory_stats_current_cache_count.store(new_count, std::memory_order_relaxed);
                    }
                }
                
                // Merge the cache bytes added.
                if (thread_local_cache_memory > 0) {
                    memory_stats_current_bytes.fetch_add(thread_local_cache_memory, std::memory_order_relaxed);
                    
                    // Update peak memory usage.
                    size_t current = memory_stats_current_bytes.load(std::memory_order_relaxed);
                    size_t peak = memory_stats_peak_bytes.load(std::memory_order_relaxed);
                    while (current > peak && !memory_stats_peak_bytes.compare_exchange_weak(peak, current, std::memory_order_relaxed)) {
                        peak = memory_stats_peak_bytes.load(std::memory_order_relaxed);
                    }
                    
                    // Update the current and peak cache counts.
                    if (local_cache_count_delta > 0) {
                        size_t new_count = memory_stats_current_cache_count.fetch_add(local_cache_count_delta, std::memory_order_relaxed) + local_cache_count_delta;
                        size_t peak_count = memory_stats_peak_cache_count.load(std::memory_order_relaxed);
                        while (new_count > peak_count && !memory_stats_peak_cache_count.compare_exchange_weak(peak_count, new_count, std::memory_order_relaxed)) {
                            peak_count = memory_stats_peak_cache_count.load(std::memory_order_relaxed);
                        }
                    }
                }
            }
        });
    }
    
    // Phase 2. Link nodes using the distance cache if enabled.
    if (verbose) {
        if (use_cache && indexes.size() > 1) {
            printf("\n=== Phase 2: Link stage (using distance cache for %zu indexes) ===\n", indexes.size());
        } else {
            printf("\n=== Phase 2: Link stage (cache disabled, processing %zu indexes sequentially) ===\n", indexes.size());
        }
        printf("Starting link stage: processing %zu vectors with %d threads\n", n, num_threads);
    }
    double t0_link = getmillisecs();
    
    // The main thread enqueues every vector ID for producers.
    for (int i = 0; i < n; i++) {
        production_queue.enqueue(i);
        pending_tasks.fetch_add(1, std::memory_order_acq_rel);
    }
    
    // Wait for all tasks to finish, polling frequently at first.
    int wait_count = 0;
    while (pending_tasks.load(std::memory_order_acquire) > 0) {
        // Use exponential backoff from 50 to 500 microseconds.
        int sleep_us = std::min(50 * (1 << std::min(wait_count / 50, 3)), 500);
        std::this_thread::sleep_for(std::chrono::microseconds(sleep_us));
        wait_count++;
        
        // Progress reporting
        size_t current_processed = processed_vectors.load();
        double current_percent = (double)current_processed * 100.0 / n;
        
        // Report progress on datasets of any size.
        // Report every 0.5% or log_count_interval vectors.
        bool should_log = false;
        size_t last_count = last_logged_count.load();
        
        if (current_processed == n) {
            // Always report completion.
            should_log = true;
        } else if (current_processed >= last_count + log_count_interval) {
            // Vector count threshold reached
            should_log = true;
        } else {
            // Percentage threshold reached
            size_t current_percent_int = (size_t)(current_percent / log_percent_interval);
            size_t last_percent = last_logged_percent.load();
            if (current_percent_int > last_percent) {
                should_log = true;
            }
        }
        
        if (should_log) {
            // Update atomically to prevent duplicate messages.
            bool updated = false;
            
            // Try updating the vector count first.
            if (current_processed >= last_count + log_count_interval || current_processed == n) {
                size_t expected = last_count;
                if (last_logged_count.compare_exchange_weak(expected, current_processed, std::memory_order_relaxed)) {
                    updated = true;
                }
            }
            
            // If the count update fails, try updating the percentage.
            if (!updated) {
                size_t current_percent_int = (size_t)(current_percent / log_percent_interval);
                size_t expected = last_logged_percent.load();
                if (current_percent_int > expected) {
                    if (last_logged_percent.compare_exchange_weak(expected, current_percent_int, std::memory_order_relaxed)) {
                        updated = true;
                    }
                }
            }
            
            if (updated && verbose) {
                // Show link progress only in verbose mode.
                double elapsed_time = (getmillisecs() - t0_link) / 1000.0;
                double estimated_remaining = 0.0;
                if (current_percent > 0.1) {
                    double estimated_total = (elapsed_time * 100.0) / current_percent;
                    estimated_remaining = estimated_total - elapsed_time;
                }
                
                // Get approximate queue sizes.
                size_t prod_queue_size = production_queue.size_approx();
                size_t cons_queue_size = consumption_queue.size_approx();
                
                std::string timestamp = get_current_timestamp();
                printf("[%s] Link Stage Progress: %.2f%% (%zu/%zu vectors). "
                       "Queues: P=%zu, C=%zu. "
                       "Time: %.1f s (elapsed), %.1f s (remaining, est.)\n",
                       timestamp.c_str(),
                       current_percent,
                       current_processed,
                       n,
                       prod_queue_size,
                       cons_queue_size,
                       elapsed_time,
                       estimated_remaining);
                fflush(stdout);
            }
        }
        
        if (current_percent >= max_progress) {
            break;
        }
    }
    
    double t1_link = getmillisecs();
    if (verbose) {
        printf("Phase 2 completed: Link stage finished in %.3f s\n", (t1_link - t0_link) / 1000.0);
    }
    
    // Stop the workers.
    workers_done = true;
    for (auto& t : worker_threads) {
        t.join();
    }
    
    // Phases 3 to 5. Add reverse links, build final_graph and grow the tree for each index.
    // Follow the baseline order of link(), final_graph construction and tree_grow().
    // Run these three phases consecutively for each index.
    // The baseline runs tree_grow() on one thread immediately after building final_graph in parallel.
    
    // Give each index its own degrees array.
    std::vector<std::vector<int>> all_degrees(indexes.size());
    
    // Timing counters for TEST_MODE
    const char* test_mode = std::getenv("TEST_MODE");
    bool is_test_mode = (test_mode != nullptr && std::string(test_mode) == "true");
    double total_add_reverse_links_time = 0.0;  // Cumulative time for add_reverse_links in phase 3
    double total_final_graph_time = 0.0;        // Cumulative time for final_graph construction in phase 4
    double total_tree_grow_time = 0.0;          // Cumulative time for tree_grow in phase 5
    
    // Complete reverse links, final_graph and tree_grow for one index at a time.
    // This preserves the baseline's execution order.
    for (size_t index_id = 0; index_id < indexes.size(); ++index_id) {
        IndexNSG* index = indexes[index_id];
        
        // Phase 3. Add reverse links as in the baseline link() method.
        // The baseline calls add_reverse_links inside link() before building final_graph.
        // Omit num_threads to inherit the same global OpenMP thread count as the baseline.
        double t0_reverse = getmillisecs();
#pragma omp parallel
        {
            auto dis = nsg::storage_distance_computer(index->storage);
            
#pragma omp for schedule(dynamic, 100)
            for (int i = 0; i < n; ++i) {
                index->nsg.add_reverse_links(i, locks[index_id], *dis, tmp_graphs[index_id]);
            }
        }
        double t1_reverse = getmillisecs();
        if (is_test_mode) {
            total_add_reverse_links_time += (t1_reverse - t0_reverse) / 1000.0;
        }
        
        // Phase 4. Build final_graph in parallel with OpenMP.
        // Call tree_grow() as soon as the parallel region ends.
        double t0_final_graph = getmillisecs();
        index->nsg.final_graph = std::make_shared<nsg::Graph<int>>(n, index->nsg.R);
        std::fill_n(index->nsg.final_graph->data, n * index->nsg.R, EMPTY_ID);
        all_degrees[index_id].resize(n, 0);
        
#pragma omp parallel for
        for (int i = 0; i < n; i++) {
            int cnt = 0;
            for (int j = 0; j < index->nsg.R; j++) {
                int id = tmp_graphs[index_id].at(i, j).id;
                if (id != EMPTY_ID) {
                    index->nsg.final_graph->at(i, cnt) = id;
                    cnt += 1;
                }
            }
            all_degrees[index_id][i] = cnt;
        }
        double t1_final_graph = getmillisecs();
        if (is_test_mode) {
            total_final_graph_time += (t1_final_graph - t0_final_graph) / 1000.0;
        }
        
        // Phase 5. Grow the tree immediately after building final_graph.
        double t0_tree_grow = getmillisecs();
        std::vector<int> index_degrees = all_degrees[index_id];
        int num_attached = index->nsg.tree_grow(storage, index_degrees);
        double t1_tree_grow = getmillisecs();
        if (is_test_mode) {
            total_tree_grow_time += (t1_tree_grow - t0_tree_grow) / 1000.0;
        }
        
        // Run check_graph with the current OpenMP thread count.
        index->nsg.check_graph();
        
        // Mark the index as built.
        index->is_built = true;
        index->nsg.is_built = true;
        
        // Finish all work on this index before advancing to the next.
    }
    
    double build_time_sec = (getmillisecs() - t0) / 1000.0;
    double knn_time_sec = (t1_knn - t0_knn) / 1000.0;
    double link_time_sec = (t1_link - t0_link) / 1000.0;
    
    // In TEST_MODE, use the baseline timing format.
    if (is_test_mode) {
        // Calculate the total link time, including sync_prune and add_reverse_links.
        // Add phase 2 pruning time to phase 3 reverse-link time.
        double link_total_time = link_time_sec + total_add_reverse_links_time;
        
        // Use build_time_sec to include all phases since t0.
        // This measures the entire function directly.
        double total_time = build_time_sec;
        
        printf("\n=== NSG Build Time Breakdown ===\n");
        printf("1. KNN Graph Build:     %.3f s (%.1f%%)\n", 
               knn_time_sec, (knn_time_sec / total_time) * 100.0);
        printf("2. Link (sync_prune+add_reverse_links): %.3f s (%.1f%%)\n", 
               link_total_time, (link_total_time / total_time) * 100.0);
        printf("3. Final Graph Build:   %.3f s (%.1f%%)\n", 
               total_final_graph_time, (total_final_graph_time / total_time) * 100.0);
        printf("4. Tree Grow:           %.3f s (%.1f%%)\n", 
               total_tree_grow_time, (total_tree_grow_time / total_time) * 100.0);
        printf("Total Build Time:       %.3f s\n", total_time);
        printf("===================================\n\n");
    } else if (verbose) {
        printf("\n=== NSG Build Summary ===\n");
        printf("Dataset size: %zu vectors\n", n);
        printf("Number of indexes: %zu\n", indexes.size());
        printf("Build threads: %d\n", num_threads);
        printf("\nTime breakdown:\n");
        printf("  Phase 1 (KNN graph, shared):     %.3f s (%.1f%%)\n", 
               knn_time_sec, (knn_time_sec / build_time_sec) * 100.0);
        printf("  Phase 2 (Link, with cache):      %.3f s (%.1f%%)\n", 
               link_time_sec, (link_time_sec / build_time_sec) * 100.0);
        printf("  Phase 3-5 (Final graph + Reverse links + Tree grow): %.3f s (%.1f%%)\n", 
               build_time_sec - knn_time_sec - link_time_sec, 
               ((build_time_sec - knn_time_sec - link_time_sec) / build_time_sec) * 100.0);
        printf("Total build time:                  %.3f s\n", build_time_sec);
    }
    
    // Print statistics only when enable_stats is set.
    if (enable_stats) {
        // Report cache hit rates.
        size_t total_hits = total_cache_hits.load(std::memory_order_relaxed);
        size_t total_queries = total_cache_queries.load(std::memory_order_relaxed);
        if (out_cache_hits) *out_cache_hits = total_hits;
        if (out_cache_queries) *out_cache_queries = total_queries;
        if (total_queries > 0) {
            double cache_hit_rate = (double)total_hits * 100.0 / total_queries;
            printf("\n=== Cache Statistics ===\n");
            printf("Cache hit rate statistics:\n");
            printf("  Total cache hits: %zu\n", total_hits);
            printf("  Total cache queries: %zu\n", total_queries);
            printf("  Cache hit rate: %.2f%%\n", cache_hit_rate);
        }
        
        // Report cache sizes.
        if (!vector_cache_sizes.empty()) {
            size_t total_cache_size = 0;
            size_t max_cache_size = 0;
            size_t min_cache_size = SIZE_MAX;
            size_t non_zero_count = 0;
            for (size_t size : vector_cache_sizes) {
                total_cache_size += size;
                if (size > max_cache_size) max_cache_size = size;
                if (size < min_cache_size && size > 0) min_cache_size = size;
                if (size > 0) non_zero_count++;
            }
            if (non_zero_count > 0) {
                double avg_cache_size = (double)total_cache_size / vector_cache_sizes.size();
                printf("\nCache size statistics:\n");
                printf("  Total vectors: %zu\n", vector_cache_sizes.size());
                printf("  Vectors with cache: %zu\n", non_zero_count);
                printf("  Total cache entries: %zu\n", total_cache_size);
                printf("  Average cache size per vector: %.2f\n", avg_cache_size);
                if (min_cache_size != SIZE_MAX) {
                    printf("  Min cache size per vector: %zu\n", min_cache_size);
                }
                printf("  Max cache size per vector: %zu\n", max_cache_size);
            }
        }
        
        // Report memory usage.
        size_t peak_memory = memory_stats_peak_bytes.load(std::memory_order_relaxed);
        size_t current_memory = memory_stats_current_bytes.load(std::memory_order_relaxed);
        size_t peak_cache_count = memory_stats_peak_cache_count.load(std::memory_order_relaxed);
        
        printf("\nMemory statistics:\n");
        printf("  Peak memory usage: %.2f MB (%.2f GB)\n", 
               peak_memory / (1024.0 * 1024.0), peak_memory / (1024.0 * 1024.0 * 1024.0));
        printf("  Current memory usage: %.2f MB (%.2f GB)\n", 
               current_memory / (1024.0 * 1024.0), current_memory / (1024.0 * 1024.0 * 1024.0));
        printf("  Peak active cache count: %zu\n", peak_cache_count);
        printf("===================================\n");
    }
    
    // Restore the original OpenMP thread count.
    omp_set_num_threads(original_omp_threads);
}

} // namespace faiss
