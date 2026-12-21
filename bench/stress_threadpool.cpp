// Checks that parallelFor runs every index exactly once, over many back-to-back jobs.
// Usage: stress_threadpool [jobs] [v1|v2|v3|v5|v6|v7|v8]
// Set NEBULA_POOL_WORKERS to override worker count (default: hardware_concurrency - 1).

#include "pools/pool_v1.h"
#include "pools/pool_v2.h"
#include "pools/pool_v3.h"
#include "pools/pool_v5.h"
#include "pools/pool_v6.h"
#include "pools/pool_v7.h"
#include "pools/pool_v8.h"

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
    const std::string mode = argc > 2 ? argv[2] : "v8";
    const u32 workers = benchWorkerCount();

    std::unique_ptr<PoolV1> poolV1;
    std::unique_ptr<PoolV2> poolV2;
    std::unique_ptr<PoolV3> poolV3;
    std::unique_ptr<PoolV5> poolV5;
    std::unique_ptr<PoolV6> poolV6;
    std::unique_ptr<PoolV7> poolV7;
    std::unique_ptr<PoolV8> poolV8;
    if(mode == "v1") {
        poolV1 = std::make_unique<PoolV1>(workers);
    } else if(mode == "v2") {
        poolV2 = std::make_unique<PoolV2>(workers);
    } else if(mode == "v3") {
        poolV3 = std::make_unique<PoolV3>(workers);
    } else if(mode == "v5") {
        poolV5 = std::make_unique<PoolV5>(workers);
    } else if(mode == "v6") {
        poolV6 = std::make_unique<PoolV6>(workers);
    } else if(mode == "v7") {
        poolV7 = std::make_unique<PoolV7>(workers);
    } else if(mode == "v8") {
        poolV8 = std::make_unique<PoolV8>(workers);
    } else {
        std::fprintf(stderr, "Expected v1, v2, v3, v5, v6, v7 or v8, got %s\n", mode.c_str());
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
        const double itemCostNs = (job % 3 == 0) ? 5.0 : double(1000.0 / double(grain));
        if(poolV1) {
            poolV1->parallelFor(count, fn);
        } else if(poolV2) {
            poolV2->parallelFor(count, fn, grain);
        } else if(poolV3) {
            poolV3->parallelFor(count, fn, grain);
        } else if(poolV5) {
            poolV5->parallelFor(count, fn, itemCostNs);
        } else if(poolV6) {
            poolV6->parallelFor(count, fn, itemCostNs);
        } else if(poolV7) {
            poolV7->parallelFor(count, fn, itemCostNs);
        } else {
            poolV8->parallelFor(count, fn, itemCostNs);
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
