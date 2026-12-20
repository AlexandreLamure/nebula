// Checks that parallelFor runs every index exactly once, over many back-to-back jobs.
// Usage: stress_threadpool [jobs] [v1|v2|v3]
// Set NEBULA_POOL_WORKERS to override worker count (default: hardware_concurrency - 1).

#include "pools/pool_v1.h"
#include "pools/pool_v2.h"
#include "pools/pool_v3.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace nebula;

static u32 benchWorkerCount() {
    if(const char* env = std::getenv("NEBULA_POOL_WORKERS")) {
        return u32(std::strtoul(env, nullptr, 10));
    }
    return std::max(1u, std::thread::hardware_concurrency()) - 1;
}

int main(int argc, char** argv) {
    const u32 jobs = argc > 1 ? u32(std::atoi(argv[1])) : 200000;
    const std::string mode = argc > 2 ? argv[2] : "v3";
    const u32 workers = benchWorkerCount();

    std::unique_ptr<PoolV1> poolV1;
    std::unique_ptr<PoolV2> poolV2;
    std::unique_ptr<PoolV3> poolV3;
    if(mode == "v1") {
        poolV1 = std::make_unique<PoolV1>(workers);
    } else if(mode == "v2") {
        poolV2 = std::make_unique<PoolV2>(workers);
    } else if(mode == "v3") {
        poolV3 = std::make_unique<PoolV3>(workers);
    } else {
        std::fprintf(stderr, "Expected v1, v2 or v3, got %s\n", mode.c_str());
        return 1;
    }

    std::mt19937 rng(1);
    std::uniform_int_distribution<u32> countDist(0, 5000);
    std::uniform_int_distribution<u32> grainDist(1, 256);
    std::uniform_int_distribution<u32> pauseDist(0, 99);

    std::vector<std::atomic<u32>> hits(5000);

    for(u32 job = 0; job != jobs; ++job) {
        const bool random = (job % 2) == 1;
        const u32 count = random ? countDist(rng) : 1000;
        const u32 grain = random ? grainDist(rng) : 16;

        for(u32 i = 0; i != count; ++i) {
            hits[i].store(0, std::memory_order_relaxed);
        }

        const auto fn = [&](u32 i) {
            if(i >= count) {
                std::fprintf(stderr, "FAIL: job %u, count %u, grain %u: index %u out of range\n", job, count, grain, i);
                std::abort();
            }
            hits[i].fetch_add(1, std::memory_order_relaxed);
        };
        if(poolV1) {
            poolV1->parallelFor(count, fn);
        } else if(poolV2) {
            poolV2->parallelFor(count, fn, grain);
        } else {
            poolV3->parallelFor(count, fn, grain);
        }

        for(u32 i = 0; i != count; ++i) {
            if(hits[i].load(std::memory_order_relaxed) != 1) {
                std::printf("FAIL: job %u, count %u, grain %u: index %u ran %u times\n", job, count, grain, i, hits[i].load());
                return 1;
            }
        }

        // Sometimes let workers fall asleep, so some wake late into the next job
        if(pauseDist(rng) == 0) {
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
    }

    std::printf("OK: %u jobs, %u workers (%s)\n", jobs, workers, mode.c_str());
    return 0;
}
