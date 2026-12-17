#pragma once

#include <faiss/impl/ProducerConsumerDistanceComputer.h>
#include <algorithm>
#include <memory>
#include <utility>

namespace faiss {

// Preserve every ID and distance in fixed-size blocks between visits.
// Only active sources require a materialized hash table.
struct PackedVectorCache {
    static constexpr size_t block_size = 256;
    struct Block {
        std::pair<storage_idx_t, float> entries[block_size];
        std::unique_ptr<Block> next;
    };
    std::unique_ptr<Block> first;
    size_t count = 0;

    void store(const PerVectorCache& cache) {
        auto* link = &first;
        count = 0;
        for (const auto& entry : cache) {
            if (!*link) {
                *link = std::make_unique<Block>();
            }
            (*link)->entries[count % block_size] = entry;
            if (++count % block_size == 0) {
                link = &(*link)->next;
            }
        }
    }

    void load(PerVectorCache& cache) const {
        cache.reserve(count);
        const Block* block = first.get();
        for (size_t remaining = count; remaining > 0; block = block->next.get()) {
            const size_t length = std::min(remaining, block_size);
            cache.insert(block->entries, block->entries + length);
            remaining -= length;
        }
    }
};

} // namespace faiss
