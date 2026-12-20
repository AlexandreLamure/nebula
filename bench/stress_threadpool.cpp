// Checks that parallelFor runs every index exactly once, over many back-to-back jobs.
// Pass static or static-chunks as second argument to check BasePool instead.
// Run it after any change to the pool's synchronization, also under ThreadSanitizer.

#include "base_pool.h"

#include <ThreadPool.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace nebula;

int main(int argc, char** argv) {
    const u32 jobs = argc > 1 ? u32(std::atoi(argv[1])) : 200000;

    const std::string mode = argc > 2 ? argv[2] : "pool";
    std::unique_ptr<BasePool> basePool;
    if(mode == "static" || mode == "static-chunks") {
        basePool = std::make_unique<BasePool>(ThreadPool::instance().workerCount());
    }

    std::mt19937 rng(1);
    std::uniform_int_distribution<u32> countDist(1, 5000);
    std::uniform_int_distribution<u32> grainDist(1, 256);
    std::uniform_int_distribution<u32> pauseDist(0, 99);

    std::vector<std::atomic<u32>> hits(5000);

    for(u32 job = 0; job != jobs; ++job) {
        // Half the jobs are the real case: 1000 items, default grain, back to back
        const bool random = (job % 2) == 1;
        const u32 count = random ? countDist(rng) : 1000;
        const u32 grain = random ? grainDist(rng) : 64;

        for(u32 i = 0; i != count; ++i) {
            hits[i].store(0, std::memory_order_relaxed);
        }

        // Named lambda on purpose: parallelFor must accept lvalues
        const auto fn = [&](u32 i) {
            hits[i].fetch_add(1, std::memory_order_relaxed);
        };
        if(!basePool) {
            parallelFor(count, fn, grain);
        } else if(mode == "static") {
            basePool->parallelFor(count, fn);
        } else {
            basePool->parallelForChunksPerItem(count, grain, fn);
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

    std::printf("OK: %u jobs, %u workers\n", jobs, ThreadPool::instance().workerCount());
    return 0;
}
