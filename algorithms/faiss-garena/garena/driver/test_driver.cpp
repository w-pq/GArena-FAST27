#include "common.h"

#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace garena::driver;

static void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

template <typename T>
static void write_bin(const std::string& path, const std::vector<T>& values) {
    std::ofstream output(path, std::ios::binary);
    const uint32_t rows = 2, dim = 2;
    output.write(reinterpret_cast<const char*>(&rows), 4);
    output.write(reinterpret_cast<const char*>(&dim), 4);
    output.write(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(T));
}

int main() {
    try {
        const auto configs = parse_configs("16:32,64:128,64:256");
        require(configs.size() == 3, "config count");
        require(producer_index(configs) == 2, "producer ordering");

        const auto targets = parse_targets(
                "fast:qps:1:2:0.8,p99:latency:2:2:0.9", 10, 0.9, true);
        require(targets.size() == 2 && targets[1].objective == Objective::Latency,
                "target parsing");
        require(tsv_escape("a\tb\n") == "a\\tb\\n", "TSV escaping");

        GroundTruth gt{2, 2, {1, 2, 3, 4}};
        std::vector<int64_t> labels{1, 9, 4, 3};
        require(std::abs(recall(gt, labels, 2, 2) - 0.75) < 1e-12, "recall");

        std::vector<int> probes;
        const Sample tuned = tune_minimum(3, 100, 0.72, [&](int parameter) {
            probes.push_back(parameter);
            return Sample{parameter, parameter / 100.0, {1.0, 0.0}};
        });
        require(tuned.parameter == 72, "minimum tuner result");
        require(probes.front() == 3, "tuner lower bound");

        const std::string prefix = "/tmp/garena-driver-" + std::to_string(getpid());
        write_bin<float>(prefix + "-f.bin", {1.5f, -2.0f, 3.0f, 4.0f});
        write_bin<uint8_t>(prefix + "-u.bin", {1, 2, 254, 255});
        write_bin<int8_t>(prefix + "-i.bin", {-1, 2, -3, 4});
        const Matrix f = load_bin_as_float(prefix + "-f.bin", "float");
        const Matrix u = load_bin_as_float(prefix + "-u.bin", "uint8");
        const Matrix i = load_bin_as_float(prefix + "-i.bin", "int8");
        require(f.rows == 2 && f.dim == 2 && f.values[0] == 1.5f, "float bin");
        require(u.values[3] == 255.0f, "uint8 bin");
        require(i.values[2] == -3.0f, "int8 bin");
        std::remove((prefix + "-f.bin").c_str());
        std::remove((prefix + "-u.bin").c_str());
        std::remove((prefix + "-i.bin").c_str());

        std::puts("driver tests passed");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "driver test failed: %s\n", error.what());
        return 1;
    }
}
