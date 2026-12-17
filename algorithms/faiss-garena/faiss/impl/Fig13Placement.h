#pragma once

#include <atomic>
#include <cstdio>
#include <fstream>
#include <map>
#include <stdexcept>
#include <vector>
#ifdef __linux__
#include <sched.h>
#endif

namespace faiss {

// Restrict each worker to one socket, keeping the OS free to migrate it
// within that socket. Use the process's allowed CPUs, including SMT siblings.
class Fig13Placement {
#ifdef __linux__
    std::vector<cpu_set_t> sockets;
#endif
    std::atomic<bool> failed{false};

   public:
    explicit Fig13Placement(bool enabled, int workers) {
        if (!enabled) return;
#ifdef __linux__
        cpu_set_t allowed;
        if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0)
            throw std::runtime_error("Figure 13 cannot read CPU affinity");
        std::map<int, cpu_set_t> groups;
        for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
            if (!CPU_ISSET(cpu, &allowed)) continue;
            int socket;
            std::ifstream file("/sys/devices/system/cpu/cpu" +
                               std::to_string(cpu) + "/topology/physical_package_id");
            if (!(file >> socket) || socket < 0)
                throw std::runtime_error("Figure 13 cannot read CPU topology");
            CPU_SET(cpu, &groups[socket]);
        }
        if (groups.empty()) throw std::runtime_error("Figure 13 has no allowed CPUs");
        for (const auto& group : groups) {
            const int count = workers / groups.size() +
                    (sockets.size() < workers % groups.size());
            std::fprintf(stderr, "[Fig13] socket %d: %d CPUs, %d workers\n",
                         group.first, CPU_COUNT(&group.second), count);
            sockets.push_back(group.second);
        }
#else
        throw std::runtime_error("Figure 13 worker placement requires Linux");
#endif
    }

    // OpenMP retains its team across graph levels, including the calling
    // thread. Restore each mask even when a worker has no tasks in a level.
    class Scope {
        Fig13Placement& plan;
#ifdef __linux__
        cpu_set_t saved;
        bool restore = false;
#endif

       public:
        Scope(Fig13Placement& placement, int worker) : plan(placement) {
#ifdef __linux__
            if (plan.sockets.empty()) return;
            const auto& mask = plan.sockets[worker % plan.sockets.size()];
            if (sched_getaffinity(0, sizeof(saved), &saved) != 0 ||
                sched_setaffinity(0, sizeof(mask), &mask) != 0) {
                plan.failed = true;
                return;
            }
            restore = true;
            cpu_set_t actual;
            if (sched_getaffinity(0, sizeof(actual), &actual) != 0 ||
                !CPU_EQUAL(&actual, &mask))
                plan.failed = true;
#endif
        }

        ~Scope() {
#ifdef __linux__
            if (restore && sched_setaffinity(0, sizeof(saved), &saved) != 0)
                plan.failed = true;
#endif
        }
    };

    // Report errors on the caller after joining, never throw from a worker.
    void check() const {
        if (failed.load())
            throw std::runtime_error("Figure 13 failed to set or restore CPU affinity");
    }
};

} // namespace faiss
