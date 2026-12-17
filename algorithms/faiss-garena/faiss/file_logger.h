#pragma once

#include <string>
#include <fstream>
#include <filesystem>
#include <chrono>
#include <iomanip>
#include <sstream>
#include <iostream>
#include <mutex>
#include <vector>
#include <map>

namespace fs = std::filesystem;

// Results for a single query
struct QueryResult {
    int efSearch;
    float recall;
    double search_time;
    
    QueryResult(int ef, float r, double t) 
        : efSearch(ef), recall(r), search_time(t) {}
};

// Metric settings
struct PerformanceMetricConfig {
    int num_threads;
    int topK;
    double recall_threshold;
    std::string metric_type;  // "QPS" or "LATENCY"
    
    PerformanceMetricConfig(int nt, int k, double thresh, const std::string& mt)
        : num_threads(nt), topK(k), recall_threshold(thresh), metric_type(mt) {}
    
    bool operator<(const PerformanceMetricConfig& other) const {
        if (num_threads != other.num_threads) return num_threads < other.num_threads;
        if (topK != other.topK) return topK < other.topK;
        if (recall_threshold != other.recall_threshold) 
            return recall_threshold < other.recall_threshold;
        return metric_type < other.metric_type;
    }
};

// Measured performance
struct PerformanceMetricResult {
    int efSearch;
    float recall;
    double value;  // QPS or latency
    bool reached_threshold;
    
    PerformanceMetricResult() 
        : efSearch(0), recall(0.0), value(0.0), reached_threshold(false) {}
};

// Complete record for one set of build parameters
struct BuildRecord {
    int M;
    int efConstruction;
    int M0;  // Set M0 to -1 to use the default of 2 * M.
    double build_time;
    int k;  // Number of nearest neighbors requested
    std::vector<QueryResult> query_results;
    
    // Query results at the recall threshold
    bool reached_threshold;
    int threshold_efSearch;
    float threshold_recall;
    double threshold_search_time;
    
    // Measured performance
    std::map<PerformanceMetricConfig, PerformanceMetricResult> performance_metrics;
    
    BuildRecord(int m, int efc, int m0, double bt, int topk = 100) 
        : M(m), efConstruction(efc), M0(m0), build_time(bt), k(topk),
          reached_threshold(false), threshold_efSearch(0), 
          threshold_recall(0.0), threshold_search_time(0.0) {}
};

class FileLogger {
public:
    // Delete copy constructor and assignment operator
    FileLogger(const FileLogger&) = delete;
    FileLogger& operator=(const FileLogger&) = delete;

    // Get the singleton instance
    static FileLogger& getInstance() {
        static FileLogger instance; // Meyers' Singleton
        return instance;
    }

    // Initialize the logger with file path details
    void initialize(const std::string& dataset_name, const std::string& build_type, 
                   const std::string& project_root = "", double recall_threshold = 0.9,
                   bool simple_log_mode = false) {
        std::lock_guard<std::mutex> lock(log_mutex);
        if (is_initialized) {
            return;
        }

        this->recall_threshold = recall_threshold;
        this->simple_log_mode = simple_log_mode;
        
        is_initialized = true;
    }


    // Start a record for a new set of build parameters.
    void startBuildRecord(int M, int efConstruction, int M0, double build_time, int k = 100) {
        std::lock_guard<std::mutex> lock(log_mutex);
        current_record = BuildRecord(M, efConstruction, M0, build_time, k);
    }

    // Append a query result.
    void addQueryResult(int efSearch, float recall, double search_time) {
        std::lock_guard<std::mutex> lock(log_mutex);
        current_record.query_results.emplace_back(efSearch, recall, search_time);
        
        // Check whether the recall threshold has been met.
        if (!current_record.reached_threshold && recall >= recall_threshold) {
            current_record.reached_threshold = true;
            current_record.threshold_efSearch = efSearch;
            current_record.threshold_recall = recall;
            current_record.threshold_search_time = search_time;
        }
    }
    
    // Append a performance measurement.
    void addPerformanceMetric(const PerformanceMetricConfig& config, 
                             const PerformanceMetricResult& result) {
        std::lock_guard<std::mutex> lock(log_mutex);
        current_record.performance_metrics[config] = result;
    }

    // Finalize and save the current build record.
    void finishBuildRecord() {
        std::lock_guard<std::mutex> lock(log_mutex);
        
        // Append the record to the list.
        build_records.push_back(current_record);
    }


    // Return the recall threshold.
    double getRecallThreshold() const {
        return recall_threshold;
    }

private:
    // Private constructor
    FileLogger() : is_initialized(false), recall_threshold(0.9), simple_log_mode(false) {}

    std::mutex log_mutex;
    bool is_initialized;
    double recall_threshold;
    bool simple_log_mode;  // Enable concise logging.
    
    BuildRecord current_record{0, 0, -1, 0.0, 100};
    std::vector<BuildRecord> build_records;
};
