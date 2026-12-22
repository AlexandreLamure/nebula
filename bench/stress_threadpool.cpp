// Checks that parallelFor runs every index exactly once, over many back-to-back jobs and that pools shut down cleanly.
// Usage: stress_threadpool [jobs] [v1..v7|v3-spin] [shutdown rounds]
// Set NEBULA_POOL_WORKERS to override worker count (default: hardware_concurrency - 1).

#include "pools/pool_v1.h"
#include "pools/pool_v2.h"
#include "pools/pool_v3.h"
#include "pools/pool_v3_spin.h"
#include "pools/pool_v4.h"
#include "pools/pool_v5.h"
#include "pools/pool_v6.h"
#include "pools/pool_v7.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace nebula;

struct SpinningPool : PoolV3Spin {
    explicit SpinningPool(u32 workers) : PoolV3Spin(workers, 20, false) {}
};

static u32 benchWorkerCount() {
    if(const char* env = std::getenv("NEBULA_POOL_WORKERS")) {
        return u32(std::strtoul(env, nullptr, 10));
    }
    return std::max(1u, std::thread::hardware_concurrency()) - 1;
}

// Runs jobs back to back and checks every index. run(pool, job, count, grain, fn) calls parallelFor.
template<typename Pool, typename Run>
static bool checkJobs(u32 workers, u32 jobs, const Run& run) {
    Pool pool(workers);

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

        run(pool, job, count, grain, [&](u32 i) {
            if(i >= count) {
                std::fprintf(stderr, "FAIL: job %u, count %u, grain %u: index %u out of range\n", job, count, grain, i);
                std::abort();
            }
            hits[i].fetch_add(1, std::memory_order_relaxed);
        });

        for(u32 i = 0; i != count; ++i) {
            if(hits[i].load(std::memory_order_relaxed) != 1) {
                std::printf("FAIL: job %u, count %u, grain %u: index %u ran %u times\n", job, count, grain, i, hits[i].load());
                return false;
            }
        }

        // Sometimes let workers fall asleep, so some wake late into the next job
        if(pauseDist(rng) == 0) {
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
    }
    return true;
}

// Destroys pools while workers are starting, working or falling asleep. A lost wake-up hangs here.
template<typename Pool, typename Run>
static void checkShutdown(u32 workers, u32 rounds, const Run& run) {
    for(u32 round = 0; round != rounds; ++round) {
        std::atomic<u32> sum{0};
        Pool pool(workers);
        for(u32 job = 0; job != round % 4; ++job) {
            run(pool, 1, 1000, 1, [&](u32 i) { sum.fetch_add(i, std::memory_order_relaxed); });
        }
    }
}

template<typename Pool, typename Run>
static int stress(const std::string& mode, u32 jobs, u32 rounds, const Run& run) {
    const u32 workers = benchWorkerCount();
    if(!checkJobs<Pool>(workers, jobs, run)) {
        return 1;
    }
    std::printf("OK: %u jobs, %u workers (%s)\n", jobs, workers, mode.c_str());
    std::fflush(stdout);
    checkShutdown<Pool>(workers, rounds, run);
    std::printf("OK: %u shutdowns (%s)\n", rounds, mode.c_str());
    return 0;
}

int main(int argc, char** argv) {
    const u32 jobs = argc > 1 ? u32(std::atoi(argv[1])) : 200000;
    const std::string mode = argc > 2 ? argv[2] : "v7";
    const u32 rounds = argc > 3 ? u32(std::atoi(argv[3])) : 5000;

    const auto runRanges = [](auto& pool, u32, u32 count, u32, const auto& fn) { pool.parallelFor(count, fn); };
    const auto runChunks = [](auto& pool, u32, u32 count, u32 grain, const auto& fn) { pool.parallelFor(count, fn, grain); };
    // An item costs 1 ns and a chunk takes grain ns. No cutoff, except 1 job in 8 that runs inline.
    const auto runCosts = [](auto& pool, u32 job, u32 count, u32 grain, const auto& fn) {
        pool.parallelFor(count, fn, 1.0, job % 8 == 0 ? 1e12 : 0.0, double(grain));
    };

    if(mode == "v1") {
        return stress<PoolV1>(mode, jobs, rounds, runRanges);
    } else if(mode == "v2") {
        return stress<PoolV2>(mode, jobs, rounds, runChunks);
    } else if(mode == "v3") {
        return stress<PoolV3>(mode, jobs, rounds, runChunks);
    } else if(mode == "v3-spin") {
        return stress<SpinningPool>(mode, jobs, rounds, runChunks);
    } else if(mode == "v4") {
        return stress<PoolV4>(mode, jobs, rounds, runCosts);
    } else if(mode == "v5") {
        return stress<PoolV5>(mode, jobs, rounds, runCosts);
    } else if(mode == "v6") {
        return stress<PoolV6>(mode, jobs, rounds, runCosts);
    } else if(mode == "v7") {
        return stress<PoolV7>(mode, jobs, rounds, runCosts);
    }
    std::fprintf(stderr, "Unknown pool %s\n", mode.c_str());
    return 1;
}
