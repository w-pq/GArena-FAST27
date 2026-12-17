// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.
// Extended by: Parallel Vamana Builder - Distance Cache for Producer-Consumer pattern

#pragma once

#include <unordered_map>
#include <vector>
#include <cstdint>
#include <cstddef>
#include <atomic>
#include <memory>

namespace diskann
{

// Per-vector distance cache: maps node_id -> distance(query, node)
// Used to record distances during Producer's greedy search and reuse them in Consumer
using PerVectorCache = std::unordered_map<uint32_t, float>;

// Statistics for cache usage
struct CacheStats
{
    size_t hits = 0;
    size_t total = 0;
    size_t skipped_inserts = 0;

    double hit_ratio() const
    {
        return total > 0 ? (double)hits / total : 0.0;
    }
};

// Recording wrapper: records query-to-node distances during greedy search
// Used by the Producer index
class DistanceRecorder
{
  public:
    explicit DistanceRecorder(size_t capacity = 0) : _capacity(capacity), _skipped_inserts(0)
    {
        if (_capacity > 0)
        {
            _cache.reserve(_capacity);
        }
    }

    // Record a distance computation result
    inline void record(uint32_t node_id, float distance)
    {
        if (_capacity == 0 || _cache.size() < _capacity)
        {
            _cache.emplace(node_id, distance);
        }
        else
        {
            _skipped_inserts++;
        }
    }

    // Record a batch of distance computations
    inline void record_batch(const std::vector<uint32_t> &ids, const std::vector<float> &dists)
    {
        for (size_t i = 0; i < ids.size(); ++i)
        {
            record(ids[i], dists[i]);
        }
    }

    // Move the cache out (transfer ownership to consumption queue)
    std::unique_ptr<PerVectorCache> release_cache()
    {
        auto ptr = std::make_unique<PerVectorCache>(std::move(_cache));
        _cache.clear();
        if (_capacity > 0)
        {
            _cache.reserve(_capacity);
        }
        _skipped_inserts = 0;
        return ptr;
    }

    size_t cache_size() const
    {
        return _cache.size();
    }
    size_t skipped_inserts() const
    {
        return _skipped_inserts;
    }

    // Direct access to cache (for cases where move isn't needed)
    const PerVectorCache &cache() const
    {
        return _cache;
    }

  private:
    PerVectorCache _cache;
    size_t _capacity;
    size_t _skipped_inserts;
};

// Cached distance lookup: checks cache before computing distance
// Used by Consumer indexes
class DistanceCacheLookup
{
  public:
    explicit DistanceCacheLookup(const PerVectorCache &cache, bool track_stats = true)
        : _cache(cache), _track_stats(track_stats)
    {
    }

    // Try to look up a cached distance. Returns true if found.
    inline bool lookup(uint32_t node_id, float &distance_out)
    {
        auto it = _cache.find(node_id);
        if (it != _cache.end())
        {
            distance_out = it->second;
            if (_track_stats)
            {
                _stats.hits++;
                _stats.total++;
            }
            return true;
        }
        if (_track_stats)
        {
            _stats.total++;
        }
        return false;
    }

    // Batch lookup: fills distances where cache hits, returns a mask of misses
    // Returns number of misses
    inline size_t lookup_batch(const std::vector<uint32_t> &ids, std::vector<float> &dists_out,
                               std::vector<bool> &hit_mask)
    {
        size_t misses = 0;
        for (size_t i = 0; i < ids.size(); ++i)
        {
            auto it = _cache.find(ids[i]);
            if (it != _cache.end())
            {
                dists_out[i] = it->second;
                hit_mask[i] = true;
                if (_track_stats)
                {
                    _stats.hits++;
                }
            }
            else
            {
                hit_mask[i] = false;
                misses++;
            }
        }
        if (_track_stats)
        {
            _stats.total += ids.size();
        }
        return misses;
    }

    const CacheStats &stats() const
    {
        return _stats;
    }

  private:
    const PerVectorCache &_cache;
    CacheStats _stats;
    bool _track_stats;
};

// Global accumulator for cache statistics across all worker threads
struct GlobalCacheStats
{
    std::atomic<size_t> total_hits{0};
    std::atomic<size_t> total_queries{0};

    void accumulate(const CacheStats &local_stats)
    {
        total_hits.fetch_add(local_stats.hits, std::memory_order_relaxed);
        total_queries.fetch_add(local_stats.total, std::memory_order_relaxed);
    }

    double hit_ratio() const
    {
        size_t t = total_queries.load(std::memory_order_relaxed);
        return t > 0 ? (double)total_hits.load(std::memory_order_relaxed) / t : 0.0;
    }
};

} // namespace diskann
