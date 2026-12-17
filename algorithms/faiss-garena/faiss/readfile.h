#pragma once

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sys/fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/types.h>
#include <unistd.h>
#include <vector>
#include <stdexcept>
#include <string>


#define ID_TYPE int
class VectorReader {
public:
    /**
     * @brief Constructs a VectorReader.
     * @param filename The path to the vector file.
     * @param type The data type of the vectors (0: uint8_t, 1: int8_t, 2: float).
     */
    VectorReader(const char* filename, int type) : type(type), f(nullptr), nvecs(0), dim(0) {
        // Open file
        f = fopen(filename, "rb");
        if (!f) {
            throw std::runtime_error(std::string("Cannot open file: ") + filename);
        }

        // Read header: [nvecs (int), dim (int)]
        size_t nread1 = fread(&nvecs, sizeof(int), 1, f);
        size_t nread2 = fread(&dim, sizeof(int), 1, f);
        if (nread1 != 1 || nread2 != 1) {
            fclose(f);
            f = nullptr;
            throw std::runtime_error(std::string("Failed to read file header from: ") + filename);
        }

        // Verify file size matches expected size
        struct stat sb;
        if (fstat(fileno(f), &sb) == -1) {
            fclose(f);
            f = nullptr;
            throw std::runtime_error("fstat failed");
        }
        
        long long expected_size = 2 * sizeof(int) + get_vector_data_size() * nvecs;
        if (sb.st_size != expected_size) {
            fprintf(stderr, "Warning: File size %lld doesn't match expected size %lld (nvecs=%d, dim=%d, type=%d)\n", 
                    (long long)sb.st_size, expected_size, nvecs, dim, type);
        }
    }

    ~VectorReader() {
        if (f) {
            fclose(f);
        }
    }

    /**
     * @brief Reads a batch of vectors from the file.
     * @param start_idx The starting index of the vector to read.
     * @param batch_size The number of vectors to read.
     * @return A pointer to the read data, converted to float. The caller is responsible for deleting the returned array.
     */
    float* read_batch(int start_idx, int batch_size) {
        if (start_idx < 0 || start_idx + batch_size > nvecs) {
            fprintf(stderr, "Error: Invalid read range. Start: %d, Batch size: %d, Total vectors: %d\n", 
                    start_idx, batch_size, nvecs);
            return nullptr;
        }

        long long total_elements = (long long)batch_size * dim;
        float* float_data = new float[total_elements];
        
        // Calculate file offset for the batch
        long long header_size = 2 * sizeof(int);
        long long vector_size = get_vector_data_size();
        long long offset = header_size + (long long)start_idx * vector_size;
        
        fseek(f, offset, SEEK_SET);

        if (type == 0) { // uint8_t vectors
            uint8_t* raw_data = new uint8_t[total_elements];
            assert(fread(raw_data, sizeof(uint8_t), total_elements, f) == total_elements);
            
            for (long long i = 0; i < total_elements; ++i) {
                float_data[i] = static_cast<float>(raw_data[i]);
            }
            delete[] raw_data;

        } else if (type == 1) { // int8_t vectors
            int8_t* raw_data = new int8_t[total_elements];
            assert(fread(raw_data, sizeof(int8_t), total_elements, f) == total_elements);
            
            for (long long i = 0; i < total_elements; ++i) {
                float_data[i] = static_cast<float>(raw_data[i]);
            }
            delete[] raw_data;

        } else if (type == 2) { // float vectors
            assert(fread(float_data, sizeof(float), total_elements, f) == total_elements);
            
        } else {
            delete[] float_data;
            throw std::runtime_error("Unsupported vector data type: " + std::to_string(type));
        }
        
        return float_data;
    }

    void read_batch_into(int start_idx, int batch_size, float* dest) {
        if (start_idx < 0 || start_idx + batch_size > nvecs) {
            fprintf(stderr, "Error: Invalid read range. Start: %d, Batch size: %d, Total vectors: %d\n",
                    start_idx, batch_size, nvecs);
            return;
        }

        long long total_elements = (long long)batch_size * dim;

        long long header_size = 2 * sizeof(int);
        long long vector_size = get_vector_data_size();
        long long offset = header_size + (long long)start_idx * vector_size;

        fseek(f, offset, SEEK_SET);

        if (type == 0) {
            if ((long long)cache_u8.size() < total_elements) {
                cache_u8.resize((size_t)total_elements);
            }
            assert(fread(cache_u8.data(), sizeof(uint8_t), total_elements, f) == total_elements);
            for (long long i = 0; i < total_elements; ++i) {
                dest[i] = static_cast<float>(cache_u8[i]);
            }
        } else if (type == 1) {
            if ((long long)cache_i8.size() < total_elements) {
                cache_i8.resize((size_t)total_elements);
            }
            assert(fread(cache_i8.data(), sizeof(int8_t), total_elements, f) == total_elements);
            for (long long i = 0; i < total_elements; ++i) {
                dest[i] = static_cast<float>(cache_i8[i]);
            }
        } else if (type == 2) {
            assert(fread(dest, sizeof(float), total_elements, f) == total_elements);
        } else {
            throw std::runtime_error("Unsupported vector data type: " + std::to_string(type));
        }
    }

    /**
     * @brief Reads a single vector from the file.
     * @param index The index of the vector to read.
     * @return A pointer to the read vector data, converted to float.
     */
    float* read_vector(int index) {
        return read_batch(index, 1);
    }

    int get_dim() const { return dim; }
    int get_nvecs() const { return nvecs; }
    int get_type() const { return type; }

    /**
     * @brief Gets the size of vector data in bytes for one vector.
     */
    size_t get_vector_data_size() const {
        if (type == 0) {
            return dim * sizeof(uint8_t);
        } else if (type == 1) {
            return dim * sizeof(int8_t);
        } else if (type == 2) {
            return dim * sizeof(float);
        }
        return 0;
    }

    /**
     * @brief Gets the total file size in bytes.
     */
    long long get_total_file_size() const {
        return 2 * sizeof(int) + get_vector_data_size() * nvecs;
    }

    /**
     * @brief Checks if the actual file size matches the expected size.
     * @return true if file size matches, false otherwise.
     */
    bool verify_file_size() const {
        if (!f) {
            return false;
        }
        struct stat sb;
        if (fstat(fileno(f), &sb) == -1) {
            return false;
        }
        long long expected_size = get_total_file_size();
        return sb.st_size == expected_size;
    }

private:
    int type;      // Data type: 0 (uint8_t), 1 (int8_t), 2 (float)
    FILE* f;       // File handle
    int nvecs;     // Number of vectors
    int dim;       // Dimension of each vector
    std::vector<uint8_t> cache_u8;
    std::vector<int8_t> cache_i8;
};

inline int read_groundtruth_k(const char *filename) {
    FILE *file = fopen(filename, "rb");
    if (!file) {
        return -1;
    }
    int n, k;
    if (fread(&n, sizeof(int), 1, file) != 1 ||
        fread(&k, sizeof(int), 1, file) != 1) {
        fclose(file);
        return -1;
    }
    fclose(file);
    return k;
}

inline ID_TYPE *read_groundtruth(const char *filename, int num_queries_to_read = 0) {
   
    // Original implementation for type 0 and 1
    FILE *file = fopen(filename, "rb");
    if (!file) {
        perror("Failed to open file");
        return NULL;
    }

    int n, k;
    if (fread(&n, sizeof(int), 1, file) != 1 ||
        fread(&k, sizeof(int), 1, file) != 1) {
        perror("Failed to read n or k");
        fclose(file);
        return NULL;
    }

    // If num_queries_to_read is set, read ground truth only for that many leading queries.
    int queries_to_read = (num_queries_to_read > 0 && num_queries_to_read < n) ? num_queries_to_read : n;
    
    ID_TYPE *data_id = new ID_TYPE[queries_to_read * k];
    
    for (int i = 0; i < queries_to_read; i++) {
        if (fread(&data_id[i * k], sizeof(int), k, file) != k) {
            perror("Failed to read data");
            delete[] data_id;
            fclose(file);
            return NULL;
        }
    }

    fclose(file);
    return data_id;
    
}
