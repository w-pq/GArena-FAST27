#pragma once

#include <getopt.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace garena::driver {

enum class Objective { Qps, Latency };

struct Target {
    std::string name;
    Objective objective;
    uint32_t result_k;
    uint32_t gt_scope;
    double recall;
};

struct Config {
    int degree;
    int build_beam;
};

struct Options {
    std::string data_path, query_path, gt_path, configs, data_type = "float";
    std::string targets, method = "queue", save_index, hit_ratio_log_path;
    uint32_t recall_at = 10;
    int build_threads = std::min(128u, std::max(1u, std::thread::hardware_concurrency()));
    int query_threads = build_threads;
    int search_parameter = 0;
    size_t cache_capacity = 20000;
    size_t scheduler_window = 100;
    double target_recall = 0.9;
    double batch_ratio = 0.01;
    double curve_probe_ratio = 0.0;
    double hit_ratio_interval = 0.0;
    bool targets_provided = false;
    bool tsv = false;
    bool analysis_mode = false;
    bool ada_ef = false;
    size_t ada_ef_samples = 200;
    size_t ada_ef_statistics = 0;
    int ada_ef_min_ef = 1;
    int ada_ef_max_ef = 4096;
    std::string ada_ef_model;
};

struct Matrix {
    uint32_t rows = 0, dim = 0;
    std::vector<float> values;
};

struct GroundTruth {
    uint32_t rows = 0, k = 0;
    std::vector<uint32_t> ids;
};

struct Measurement {
    double qps = 0.0;
    double latency_ms = 0.0;
};

struct Sample {
    int parameter = 0;
    double recall = 0.0;
    Measurement measurement;
    double ada_ef_tuning_us = 0.0;
    double ada_ef_tuning_per_query_us = 0.0;
    double ada_ef_average_ef = 0.0;
};

struct AdaEFMeasurement {
    double tuning_us = 0.0;
    double tuning_per_query_us = 0.0;
    double average_ef = 0.0;
};

struct BuildStats {
    double seconds = 0.0;
    double cache_hit_ratio = 0.0;
    size_t cache_hits = 0;
    size_t cache_queries = 0;
    size_t peak_scheduler_backlog = 0;
    size_t produced_tasks = 0;
    size_t consumed_tasks = 0;
    size_t window_throttles = 0;
    size_t empty_polls = 0;
    double worker_idle_time_ms = 0.0;
    double barrier_wait_time_ms = 0.0;
    size_t peak_cache_count = 0;
    size_t peak_cache_entries = 0;
    double distance_compute_time_ms = 0.0;
    double cache_read_time_ms = 0.0;
    double cache_write_time_ms = 0.0;
};

inline void checked_read(std::ifstream& input, char* data, size_t bytes, const std::string& path) {
    if (bytes && !input.read(data, static_cast<std::streamsize>(bytes))) {
        throw std::runtime_error("truncated bin file: " + path);
    }
}

inline Matrix load_bin_as_float(const std::string& path, const std::string& type) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("cannot open " + path);
    Matrix matrix;
    checked_read(input, reinterpret_cast<char*>(&matrix.rows), 4, path);
    checked_read(input, reinterpret_cast<char*>(&matrix.dim), 4, path);
    const size_t count = static_cast<size_t>(matrix.rows) * matrix.dim;
    if (matrix.rows && count / matrix.rows != matrix.dim) {
        throw std::runtime_error("bin dimensions overflow: " + path);
    }
    matrix.values.resize(count);
    if (type == "float") {
        checked_read(input, reinterpret_cast<char*>(matrix.values.data()), count * sizeof(float), path);
    } else if (type == "uint8") {
        std::vector<uint8_t> source(count);
        checked_read(input, reinterpret_cast<char*>(source.data()), count, path);
        std::transform(source.begin(), source.end(), matrix.values.begin(),
                       [](uint8_t value) { return static_cast<float>(value); });
    } else if (type == "int8") {
        std::vector<int8_t> source(count);
        checked_read(input, reinterpret_cast<char*>(source.data()), count, path);
        std::transform(source.begin(), source.end(), matrix.values.begin(),
                       [](int8_t value) { return static_cast<float>(value); });
    } else {
        throw std::runtime_error("unsupported data_type '" + type + "'");
    }
    return matrix;
}

inline GroundTruth load_ground_truth(const std::string& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("cannot open " + path);
    GroundTruth gt;
    checked_read(input, reinterpret_cast<char*>(&gt.rows), 4, path);
    checked_read(input, reinterpret_cast<char*>(&gt.k), 4, path);
    const size_t count = static_cast<size_t>(gt.rows) * gt.k;
    if (gt.rows && count / gt.rows != gt.k) throw std::runtime_error("GT dimensions overflow: " + path);
    gt.ids.resize(count);
    checked_read(input, reinterpret_cast<char*>(gt.ids.data()), count * sizeof(uint32_t), path);
    return gt;
}

inline std::vector<std::string> split(const std::string& value, char delimiter) {
    std::vector<std::string> fields;
    size_t start = 0;
    do {
        const size_t end = value.find(delimiter, start);
        fields.push_back(value.substr(start, end - start));
        if (end == std::string::npos) break;
        start = end + 1;
    } while (true);
    return fields;
}

inline uint32_t parse_u32(const std::string& token) {
    if (token.empty()) throw std::runtime_error("empty unsigned integer");
    errno = 0;
    char* end = nullptr;
    const unsigned long long value = std::strtoull(token.c_str(), &end, 10);
    if (errno == ERANGE || *end || value > std::numeric_limits<uint32_t>::max())
        throw std::runtime_error("bad unsigned integer '" + token + "'");
    return static_cast<uint32_t>(value);
}

inline double parse_finite(const std::string& token) {
    if (token.empty()) throw std::runtime_error("empty number");
    errno = 0;
    char* end = nullptr;
    const double value = std::strtod(token.c_str(), &end);
    if (errno == ERANGE || *end || !std::isfinite(value))
        throw std::runtime_error("bad number '" + token + "'");
    return value;
}

inline std::vector<Config> parse_configs(const std::string& text) {
    std::vector<Config> configs;
    for (const auto& item : split(text, ',')) {
        const auto fields = split(item, ':');
        if (fields.size() != 2 || fields[0].empty() || fields[1].empty())
            throw std::runtime_error("bad config '" + item + "', expected degree:build_beam");
        const int degree = std::stoi(fields[0]);
        const int beam = std::stoi(fields[1]);
        if (degree <= 0 || beam <= 0) throw std::runtime_error("config values must be positive");
        configs.push_back({degree, beam});
    }
    if (configs.empty()) throw std::runtime_error("--configs must not be empty");
    return configs;
}

inline std::vector<Target> parse_targets(
        const std::string& text, uint32_t recall_at, double default_recall, bool provided) {
    if (!provided) {
        if (!recall_at || default_recall <= 0.0 || default_recall > 1.0)
            throw std::runtime_error("default target requires recall_at > 0 and recall in (0,1]");
        return {{"default", Objective::Qps, recall_at, recall_at, default_recall}};
    }
    std::vector<Target> targets;
    for (const auto& item : split(text, ',')) {
        const auto fields = split(item, ':');
        if (fields.size() != 5 ||
            std::any_of(fields.begin(), fields.end(), [](const auto& field) { return field.empty(); }))
            throw std::runtime_error(
                    "bad target '" + item + "', expected name:objective:result_k:gt_k:target_recall");
        Objective objective;
        if (fields[1] == "qps") objective = Objective::Qps;
        else if (fields[1] == "latency") objective = Objective::Latency;
        else throw std::runtime_error("target objective must be 'qps' or 'latency'");
        const uint32_t result_k = parse_u32(fields[2]);
        const uint32_t gt_scope = parse_u32(fields[3]);
        const double recall = parse_finite(fields[4]);
        if (!result_k || result_k > gt_scope || recall <= 0.0 || recall > 1.0)
            throw std::runtime_error("target requires 1 <= result_k <= gt_k and recall in (0,1]");
        targets.push_back({fields[0], objective, result_k, gt_scope, recall});
    }
    if (targets.empty()) throw std::runtime_error("--targets must contain at least one target");
    return targets;
}

inline std::string tsv_escape(const std::string& value) {
    std::string result;
    for (char ch : value) {
        if (ch == '\\') result += "\\\\";
        else if (ch == '\t') result += "\\t";
        else if (ch == '\n') result += "\\n";
        else if (ch == '\r') result += "\\r";
        else result += ch;
    }
    return result;
}

template <typename Label>
double recall(const GroundTruth& gt, const std::vector<Label>& labels, uint32_t result_k,
              uint32_t gt_scope) {
    size_t hits = 0;
    for (uint32_t i = 0; i < gt.rows; ++i)
        for (uint32_t j = 0; j < result_k; ++j)
            for (uint32_t m = 0; m < gt_scope; ++m)
                if (labels[static_cast<size_t>(i) * result_k + j] >= 0 &&
                    static_cast<uint64_t>(labels[static_cast<size_t>(i) * result_k + j]) ==
                            gt.ids[static_cast<size_t>(i) * gt.k + m]) {
                    ++hits;
                    break;
                }
    return static_cast<double>(hits) / (static_cast<size_t>(gt.rows) * result_k);
}

template <typename Search>
Measurement measure(Objective objective, uint32_t nq, uint32_t batch_size, Search&& search) {
    using Clock = std::chrono::steady_clock;
    if (objective == Objective::Qps) {
        const auto begin = Clock::now();
        search(0, nq);
        const double seconds = std::chrono::duration<double>(Clock::now() - begin).count();
        return {seconds > 0.0 ? nq / seconds : 0.0, 0.0};
    }
    double seconds = 0.0;
    uint32_t batches = 0;
    batch_size = std::max(1u, std::min(batch_size, nq));
    for (uint32_t offset = 0; offset < nq; offset += batch_size) {
        const auto begin = Clock::now();
        search(offset, std::min(batch_size, nq - offset));
        seconds += std::chrono::duration<double>(Clock::now() - begin).count();
        ++batches;
    }
    return {0.0, batches ? seconds * 1000.0 / batches : 0.0};
}

template <typename Evaluate>
Sample tune_minimum(int lower, int upper, double target, Evaluate&& evaluate) {
    if (lower <= 0 || upper < lower) throw std::runtime_error("invalid tuner bounds");
    Sample low_sample = evaluate(lower);
    if (low_sample.recall >= target) return low_sample;
    int low = lower;
    Sample high_sample = low_sample;
    int high = lower;
    while (high < upper) {
        high = high > upper / 2 ? upper : high * 2;
        high_sample = evaluate(high);
        if (high_sample.recall >= target) break;
        low = high;
    }
    if (high_sample.recall < target) return high_sample;
    while (high - low > 1) {
        const int mid = low + (high - low) / 2;
        Sample sample = evaluate(mid);
        if (sample.recall >= target) {
            high = mid;
            high_sample = std::move(sample);
        } else {
            low = mid;
        }
    }
    return high_sample.parameter == high ? high_sample : evaluate(high);
}

template <typename Adapter>
inline size_t producer_index(const std::vector<Config>& configs) {
    return Adapter::producer_index(configs);
}

inline size_t producer_index(const std::vector<Config>& configs) {
    return static_cast<size_t>(std::max_element(
            configs.begin(), configs.end(), [](const Config& a, const Config& b) {
                return a.degree < b.degree ||
                        (a.degree == b.degree && a.build_beam < b.build_beam);
            }) - configs.begin());
}

inline Options parse_cli(int argc, char** argv, bool serial, bool nsg, int default_threads) {
    Options options;
    options.build_threads = options.query_threads = default_threads;
    static option long_options[] = {
        {"data_path", required_argument, nullptr, 0}, {"query_path", required_argument, nullptr, 0},
        {"gt_path", required_argument, nullptr, 0}, {"configs", required_argument, nullptr, 0},
        {"data_type", required_argument, nullptr, 0}, {"recall_at", required_argument, nullptr, 0},
        {"targets", required_argument, nullptr, 0}, {"build_threads", required_argument, nullptr, 0},
        {"query_threads", required_argument, nullptr, 0}, {"target_recall", required_argument, nullptr, 0},
        {"batch_ratio", required_argument, nullptr, 0},
        {"curve_probe_ratio", required_argument, nullptr, 0},
        {"save_index", required_argument, nullptr, 0},
        {"method", required_argument, nullptr, 0}, {"cache_capacity", required_argument, nullptr, 0},
        {"scheduler_window", required_argument, nullptr, 0},
        {"search_L", required_argument, nullptr, 0}, {"tsv", no_argument, nullptr, 0},
        {"analysis_mode", no_argument, nullptr, 0},
        {"hit_ratio_log_path", required_argument, nullptr, 0},
        {"hit_ratio_interval", required_argument, nullptr, 0},
        {"ada_ef", no_argument, nullptr, 0},
        {"ada_ef_samples", required_argument, nullptr, 0},
        {"ada_ef_statistics", required_argument, nullptr, 0},
        {"ada_ef_min_ef", required_argument, nullptr, 0},
        {"ada_ef_max_ef", required_argument, nullptr, 0},
        {"ada_ef_model", required_argument, nullptr, 0},
        {"help", no_argument, nullptr, 'h'}, {nullptr, 0, nullptr, 0}};
    int index = 0, value;
    while ((value = getopt_long(argc, argv, "h", long_options, &index)) != -1) {
        if (value == 'h') {
            std::fprintf(stderr,
                    "Usage: %s --data_path PATH --configs P1:P2,... "
                    "%s[--data_type float|uint8|int8] [--targets SPEC] [--tsv]\n",
                    argv[0], serial ? "--query_path PATH --gt_path PATH " : "");
            std::exit(0);
        }
        if (value != 0) throw std::runtime_error("invalid option");
        const std::string name = long_options[index].name;
        if (name == "data_path") options.data_path = optarg;
        else if (name == "query_path") options.query_path = optarg;
        else if (name == "gt_path") options.gt_path = optarg;
        else if (name == "configs") options.configs = optarg;
        else if (name == "data_type") options.data_type = optarg;
        else if (name == "recall_at") options.recall_at = parse_u32(optarg);
        else if (name == "targets") options.targets = optarg, options.targets_provided = true;
        else if (name == "build_threads") options.build_threads = std::stoi(optarg);
        else if (name == "query_threads") options.query_threads = std::stoi(optarg);
        else if (name == "target_recall") options.target_recall = parse_finite(optarg);
        else if (name == "batch_ratio") options.batch_ratio = parse_finite(optarg);
        else if (name == "curve_probe_ratio") options.curve_probe_ratio = parse_finite(optarg);
        else if (name == "save_index") options.save_index = optarg;
        else if (name == "method") options.method = optarg;
        else if (name == "cache_capacity") options.cache_capacity = std::stoull(optarg);
        else if (name == "scheduler_window") options.scheduler_window = std::stoull(optarg);
        else if (name == "search_L") options.search_parameter = std::stoi(optarg);
        else if (name == "tsv") options.tsv = true;
        else if (name == "analysis_mode") options.analysis_mode = true;
        else if (name == "hit_ratio_log_path") options.hit_ratio_log_path = optarg;
        else if (name == "hit_ratio_interval") options.hit_ratio_interval = parse_finite(optarg);
        else if (name == "ada_ef") options.ada_ef = true;
        else if (name == "ada_ef_samples") options.ada_ef_samples = std::stoull(optarg);
        else if (name == "ada_ef_statistics") options.ada_ef_statistics = std::stoull(optarg);
        else if (name == "ada_ef_min_ef") options.ada_ef_min_ef = std::stoi(optarg);
        else if (name == "ada_ef_max_ef") options.ada_ef_max_ef = std::stoi(optarg);
        else if (name == "ada_ef_model") options.ada_ef_model = optarg;
    }
    if (options.data_path.empty() || options.configs.empty())
        throw std::runtime_error("--data_path and --configs are required");
    if (options.query_path.empty() != options.gt_path.empty())
        throw std::runtime_error("pass both --query_path and --gt_path, or neither");
    if (options.build_threads <= 0 || options.query_threads <= 0)
        throw std::runtime_error("thread counts must be positive");
    if (!serial && options.scheduler_window == 0)
        throw std::runtime_error("--scheduler_window must be positive");
    if (options.hit_ratio_interval < 0.0)
        throw std::runtime_error("--hit_ratio_interval must be non-negative");
    if (!options.hit_ratio_log_path.empty() && options.hit_ratio_interval <= 0.0)
        throw std::runtime_error("--hit_ratio_log_path requires --hit_ratio_interval > 0");
    if (options.target_recall <= 0.0 || options.target_recall > 1.0)
        throw std::runtime_error("--target_recall must be in (0,1]");
    if (serial && !nsg && options.batch_ratio < 0.0)
        throw std::runtime_error("--batch_ratio must be non-negative");
    if (options.curve_probe_ratio < 0.0 || options.curve_probe_ratio >= 1.0)
        throw std::runtime_error("--curve_probe_ratio must be in [0,1)");
    if (nsg && options.search_parameter < 0)
        throw std::runtime_error("--search_L must be non-negative");
    if (options.ada_ef && (!serial || nsg))
        throw std::runtime_error("--ada_ef is supported by serial HNSW only");
    if (options.ada_ef && options.query_path.empty())
        throw std::runtime_error("--ada_ef requires query and ground-truth paths");
    if (options.ada_ef && (!options.ada_ef_samples || options.ada_ef_min_ef <= 0 ||
                           options.ada_ef_max_ef < options.ada_ef_min_ef))
        throw std::runtime_error("Ada-EF sample count, min ef, and max ef must be valid");
    return options;
}

inline void validate_evaluation(const Matrix& base, const Matrix& query, const GroundTruth& gt,
                                const std::vector<Target>& targets) {
    if (query.dim != base.dim) throw std::runtime_error("query dimension does not match base");
    if (gt.rows != query.rows) throw std::runtime_error("GT query count does not match query count");
    for (const auto& target : targets)
        if (target.gt_scope > gt.k) throw std::runtime_error("GT k is smaller than requested gt_k");
}

inline void emit_result(const char* mode, const Target& target, const Config& config,
                        double build_s, double batch_build_s, double eval_s, const Sample& sample) {
    const std::string name = tsv_escape(target.name);
    std::printf("result\t%s\t%s\t%u\t%.9f\t%d\t%d\t", mode, name.c_str(), target.result_k,
                target.recall, config.degree, config.build_beam);
    if (build_s >= 0.0) std::printf("%.6f", build_s);
    std::printf("\t");
    if (batch_build_s >= 0.0) std::printf("%.6f", batch_build_s);
    std::printf("\t%.6f\t%.6f\t", eval_s, sample.recall);
    if (target.objective == Objective::Qps) std::printf("%.6f\t", sample.measurement.qps);
    else std::printf("\t%.9f", sample.measurement.latency_ms);
    std::printf("\t%d\n", sample.parameter);
}

inline void emit_curve_point(const char* mode, const Target& target, const Config& config,
                             const Sample& sample, bool is_anchor) {
    const std::string name = tsv_escape(target.name);
    std::printf("curve_point\t%s\t%s\t%u\t%.9f\t%d\t%d\t%d\t%.6f\t",
                mode, name.c_str(), target.result_k, target.recall, config.degree,
                config.build_beam, sample.parameter, sample.recall);
    if (target.objective == Objective::Qps) std::printf("%.6f\t", sample.measurement.qps);
    else std::printf("\t");
    if (target.objective == Objective::Latency) std::printf("%.6f\t", sample.measurement.latency_ms);
    else std::printf("\t");
    std::printf("%d\n", is_anchor ? 1 : 0);
}

}  // namespace garena::driver
