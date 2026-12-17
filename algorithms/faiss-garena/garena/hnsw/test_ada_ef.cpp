#include <faiss/IndexHNSW.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include <unistd.h>

namespace {

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

} // namespace

int main() {
    try {
        constexpr int dimension = 4;
        constexpr int base_count = 128;
        constexpr int query_count = 12;
        constexpr int k = 5;

        std::vector<float> base(base_count * dimension);
        for (int row = 0; row < base_count; ++row) {
            for (int column = 0; column < dimension; ++column) {
                base[row * dimension + column] =
                        std::sin(row * 0.17f + column * 0.31f) + row * 0.002f;
            }
        }
        std::vector<float> queries(query_count * dimension);
        for (int row = 0; row < query_count; ++row) {
            std::copy_n(
                    base.data() + row * dimension,
                    dimension,
                    queries.data() + row * dimension);
            queries[row * dimension] += 0.001f;
        }

        std::vector<faiss::idx_t> ground_truth(query_count * k);
        for (int query = 0; query < query_count; ++query) {
            std::vector<std::pair<float, faiss::idx_t>> candidates;
            candidates.reserve(base_count);
            for (int row = 0; row < base_count; ++row) {
                float distance = 0.0f;
                for (int column = 0; column < dimension; ++column) {
                    const float delta = queries[query * dimension + column] -
                            base[row * dimension + column];
                    distance += delta * delta;
                }
                candidates.emplace_back(distance, row);
            }
            std::partial_sort(
                    candidates.begin(),
                    candidates.begin() + k,
                    candidates.end());
            for (int result = 0; result < k; ++result) {
                ground_truth[query * k + result] = candidates[result].second;
            }
        }

        faiss::IndexHNSWFlat index(dimension, 8, faiss::METRIC_L2);
        index.hnsw.efConstruction = 32;
        index.add(base_count, base.data());

        std::vector<float> distances(query_count * k);
        std::vector<faiss::idx_t> labels(query_count * k);
        faiss::SearchParametersHNSW ordinary;
        ordinary.efSearch = 32;
        index.search(
                query_count,
                queries.data(),
                k,
                distances.data(),
                labels.data(),
                &ordinary);
        require(index.get_ada_ef_timing().queries == 0,
                "Ada-EF must be off by default");

        faiss::AdaEFOfflineParameters offline;
        offline.sample_queries = 8;
        offline.statistics_count = 32;
        offline.max_ef = 64;
        index.analyze_ada_ef(
                queries.data(),
                query_count,
                ground_truth.data(),
                k,
                k,
                0.8f,
                offline);
        index.reset_ada_ef_timing();
        index.search(
                query_count,
                queries.data(),
                k,
                distances.data(),
                labels.data(),
                &ordinary);
        require(index.get_ada_ef_timing().queries == 0,
                "attached Ada-EF model must remain off by default");

        faiss::SearchParametersHNSW adaptive;
        adaptive.ada_ef = true;
        index.search(
                query_count,
                queries.data(),
                k,
                distances.data(),
                labels.data(),
                &adaptive);
        const faiss::AdaEFTimingStats timing = index.get_ada_ef_timing();
        require(timing.queries == query_count,
                "Ada-EF must tune once per query");
        require(timing.tuning_ns > 0, "Ada-EF tuning time must be recorded");

        const std::string path =
                "/tmp/faiss-ada-ef-" + std::to_string(getpid()) + ".bin";
        index.get_ada_ef_model()->save(path);
        const auto loaded = faiss::AdaEFModel::load(path);
        std::remove(path.c_str());
        require(loaded->dimension == dimension,
                "Ada-EF model dimension round trip");
        require(loaded->statistics_count == offline.statistics_count,
                "Ada-EF statistics count round trip");

        std::puts("Ada-EF tests passed");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "Ada-EF test failed: %s\n", error.what());
        return 1;
    }
}
