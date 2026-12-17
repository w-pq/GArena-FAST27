#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>

#include "index_factory.h"
#include "pq.h"
#include "utils.h"

namespace garena::vamana {

inline constexpr uint32_t kDefaultPqChunks = 64;
inline constexpr float kGraphAlpha = 1.0f;
inline constexpr bool kUseOpq = false;
inline constexpr uint32_t kPqCacheVersion = 1;

class TemporaryArtifacts {
   public:
    TemporaryArtifacts() {
        std::string pattern =
                (std::filesystem::temp_directory_path() / "garena-vamana-XXXXXX").string();
        pattern.push_back('\0');
        char* created = ::mkdtemp(pattern.data());
        if (created == nullptr) throw std::runtime_error("failed to create temporary PQ directory");
        _directory = created;
    }

    ~TemporaryArtifacts() {
        std::error_code error;
        std::filesystem::remove_all(_directory, error);
    }

    TemporaryArtifacts(const TemporaryArtifacts&) = delete;
    TemporaryArtifacts& operator=(const TemporaryArtifacts&) = delete;

    std::string prefix() const { return (_directory / "shared").string(); }

   private:
    std::filesystem::path _directory;
};

template <typename T>
struct PreparedPqData {
    std::shared_ptr<diskann::AbstractDataStore<T>> data_store;
    std::shared_ptr<diskann::AbstractDataStore<T>> pq_store;
    size_t rows = 0;
    size_t dim = 0;
    size_t pq_chunks = 0;
    double prepare_seconds = 0.0;
};

inline uint64_t fnv1a_64(const std::string& value) {
    uint64_t hash = 1469598103934665603ULL;
    for (const unsigned char byte : value) {
        hash ^= byte;
        hash *= 1099511628211ULL;
    }
    return hash;
}

inline std::string hex_hash(uint64_t value) {
    std::ostringstream stream;
    stream << std::hex << std::setfill('0') << std::setw(16) << value;
    return stream.str();
}

inline std::filesystem::path pq_cache_root(const std::filesystem::path& source_path) {
    const char* configured = std::getenv("GARENA_PQ_CACHE_DIR");
    if (configured != nullptr && configured[0] != '\0')
        return std::filesystem::path(configured);
    const std::filesystem::path temporary_root =
            std::filesystem::temp_directory_path().lexically_normal();
    const std::filesystem::path normalized_source = source_path.lexically_normal();
    const auto mismatch_result = std::mismatch(
            temporary_root.begin(), temporary_root.end(), normalized_source.begin(), normalized_source.end());
    if (mismatch_result.first == temporary_root.end())
        return source_path.parent_path() / ".garena-pq-cache";
    return std::filesystem::path("data") / "pq-cache";
}

inline bool read_cached_seconds(const std::filesystem::path& metadata_path,
        const std::string& expected_fingerprint,
        double& seconds) {
    std::ifstream stream(metadata_path);
    if (!stream) return false;
    std::string fingerprint;
    std::string line;
    while (std::getline(stream, line)) {
        const size_t separator = line.find('=');
        if (separator == std::string::npos) continue;
        const std::string key = line.substr(0, separator);
        const std::string value = line.substr(separator + 1);
        if (key == "fingerprint") {
            fingerprint = value;
        } else if (key == "pq_train_compress_seconds") {
            try {
                seconds = std::stod(value);
            } catch (const std::exception&) {
                return false;
            }
        }
    }
    return fingerprint == expected_fingerprint && seconds > 0.0;
}

inline void replace_file(const std::filesystem::path& source,
        const std::filesystem::path& destination,
        const std::string& unique_suffix) {
    const std::filesystem::path temporary = destination.string() + ".tmp." + unique_suffix;
    std::filesystem::copy_file(
            source, temporary, std::filesystem::copy_options::overwrite_existing);
    std::error_code error;
    std::filesystem::rename(temporary, destination, error);
    if (!error) return;
    std::filesystem::remove(destination, error);
    error.clear();
    std::filesystem::rename(temporary, destination, error);
    if (error) {
        std::filesystem::remove(temporary);
        throw std::runtime_error(
                "failed to publish PQ cache file '" + destination.string() + "': " + error.message());
    }
}

template <typename T>
std::shared_ptr<PreparedPqData<T>> prepare_pq_data(const std::string& data_path) {
    const auto load_begin = std::chrono::steady_clock::now();
    uint64_t rows = 0;
    uint64_t dim = 0;
    diskann::get_bin_metadata(data_path, rows, dim);
    if (rows == 0 || dim == 0) throw std::runtime_error("input data is empty");

    auto prepared = std::make_shared<PreparedPqData<T>>();
    prepared->rows = static_cast<size_t>(rows);
    prepared->dim = static_cast<size_t>(dim);
    prepared->pq_chunks = std::min<size_t>(kDefaultPqChunks, prepared->dim);

    const std::filesystem::path source_path =
            std::filesystem::absolute(data_path).lexically_normal();
    const uintmax_t source_size = std::filesystem::file_size(source_path);
    const auto source_mtime =
            std::filesystem::last_write_time(source_path).time_since_epoch().count();
    std::ostringstream identity;
    identity << "version=" << kPqCacheVersion << "\n"
             << "data_path=" << source_path.string() << "\n"
             << "data_size=" << source_size << "\n"
             << "data_mtime=" << source_mtime << "\n"
             << "data_type=" << diskann_type_to_name<T>() << "\n"
             << "rows=" << prepared->rows << "\n"
             << "dim=" << prepared->dim << "\n"
             << "pq_chunks=" << prepared->pq_chunks << "\n"
             << "use_opq=" << (kUseOpq ? 1 : 0) << "\n";
    const std::string fingerprint = hex_hash(fnv1a_64(identity.str()));
    const std::string dataset_name = source_path.parent_path().filename().string();
    const std::filesystem::path cache_dir =
            pq_cache_root(source_path) / (dataset_name + "-" + fingerprint);
    std::filesystem::create_directories(cache_dir);
    const std::string prefix = (cache_dir / "shared").string();
    const std::string pivots_path = prefix + "_pq_pivots.bin";
    const std::string compressed_path = prefix + "_pq_compressed.bin";
    const std::filesystem::path metadata_path = cache_dir / "metadata.txt";
    double pq_seconds = 0.0;
    bool cache_hit = std::filesystem::is_regular_file(pivots_path) &&
                     std::filesystem::is_regular_file(compressed_path) &&
                     read_cached_seconds(metadata_path, fingerprint, pq_seconds);
    if (cache_hit) {
        std::cout << "[PQ CACHE] hit path=" << cache_dir
                  << " train_compress_seconds=" << pq_seconds << std::endl;
    } else {
        std::cout << "[PQ CACHE] miss path=" << cache_dir << "; training and compressing"
                  << std::endl;
        auto temporary = std::make_shared<TemporaryArtifacts>();
        const std::string temporary_prefix = temporary->prefix();
        const std::string temporary_pivots = temporary_prefix + "_pq_pivots.bin";
        const std::string temporary_compressed = temporary_prefix + "_pq_compressed.bin";
        const double sample_rate = std::min(1.0,
                static_cast<double>(MAX_PQ_TRAINING_SET_SIZE) /
                        static_cast<double>(prepared->rows));
        const auto pq_begin = std::chrono::steady_clock::now();
        diskann::generate_quantized_data<T>(data_path,
                temporary_pivots,
                temporary_compressed,
                diskann::Metric::L2,
                sample_rate,
                prepared->pq_chunks,
                kUseOpq);
        pq_seconds =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - pq_begin)
                        .count();
        const std::string unique_suffix = std::to_string(
                std::chrono::steady_clock::now().time_since_epoch().count());
        replace_file(temporary_pivots, pivots_path, unique_suffix);
        replace_file(temporary_compressed, compressed_path, unique_suffix);
        const std::filesystem::path temporary_metadata =
                metadata_path.string() + ".tmp." + unique_suffix;
        {
            std::ofstream metadata(temporary_metadata);
            if (!metadata)
                throw std::runtime_error(
                        "failed to write PQ cache metadata: " + temporary_metadata.string());
            metadata << identity.str()
                     << "fingerprint=" << fingerprint << "\n"
                     << std::setprecision(17)
                     << "pq_train_compress_seconds=" << pq_seconds << "\n";
        }
        std::error_code error;
        std::filesystem::rename(temporary_metadata, metadata_path, error);
        if (error) {
            std::filesystem::remove(metadata_path, error);
            error.clear();
            std::filesystem::rename(temporary_metadata, metadata_path, error);
        }
        if (error)
            throw std::runtime_error(
                    "failed to publish PQ cache metadata: " + error.message());
        std::cout << "[PQ CACHE] stored path=" << cache_dir
                  << " train_compress_seconds=" << pq_seconds << std::endl;
    }

    prepared->data_store = diskann::IndexFactory::construct_datastore<T>(
            diskann::DataStoreStrategy::MEMORY, prepared->rows, prepared->dim, diskann::Metric::L2);
    prepared->data_store->populate_data(data_path, 0);

    auto pq_store =
            diskann::IndexFactory::construct_pq_datastore<T>(diskann::DataStoreStrategy::MEMORY,
                    prepared->rows,
                    prepared->dim,
                    diskann::Metric::L2,
                    prepared->pq_chunks,
                    kUseOpq);
    pq_store->load_precomputed(pivots_path, compressed_path);
    prepared->pq_store = std::move(pq_store);
    prepared->prepare_seconds = pq_seconds;
    const double load_seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - load_begin).count();
    std::cout << "[PROFILE] stage=shared_pq_prepare accounting=pq_train_compress seconds="
              << prepared->prepare_seconds << " cache=" << (cache_hit ? "hit" : "miss")
              << " load_wall_seconds=" << load_seconds << " points=" << prepared->rows
              << " dim=" << prepared->dim << " pq_chunks=" << prepared->pq_chunks
              << std::endl;
    return prepared;
}

}  // namespace garena::vamana
