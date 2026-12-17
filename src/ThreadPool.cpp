#include "ThreadPool.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace nebula {

// Tells the CPU we are busy-waiting, so the other hyperthread runs faster
static void cpuRelax() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#endif
}

ThreadPool& ThreadPool::instance() {
    static ThreadPool pool; // Built on first use, destroyed at program exit
    return pool;
}

ThreadPool::ThreadPool() {
    const u32 hw = std::max(1u, std::thread::hardware_concurrency());
    u32 workerCount = hw - 1; // -1 because the calling thread also works
#ifdef NEBULA_POOL_TUNING_FROM_ENV
    // Benchmarks only: environment variables override the worker count, spin time and chunk size
    if(const char* env = std::getenv("NEBULA_POOL_WORKERS")) {
        workerCount = u32(std::strtoul(env, nullptr, 10));
    }
    if(const char* env = std::getenv("NEBULA_POOL_SPIN_US")) {
        _spinUs = u32(std::strtoul(env, nullptr, 10));
    }
    if(const char* env = std::getenv("NEBULA_POOL_GRAIN")) {
        _grainIsMinGrain = std::strcmp(env, "min") == 0;
        _fixedGrain = u32(std::strtoul(env, nullptr, 10)); // 0 for "min"
    }
#endif
    _workers.reserve(workerCount);
    for(u32 i = 0; i != workerCount; ++i) {
        _workers.emplace_back([this] { workerLoop(); });
    }
}

ThreadPool::~ThreadPool() {
    {
        std::lock_guard lock(_mutex);
        _stop = true;
    }
    _workCv.notify_all();
    for(std::thread& worker : _workers) {
        worker.join(); // Wait for each workerLoop() to return
    }
}

void ThreadPool::drain(const Job& job) {
    const u64 tag = u64(job.id) << 32;
    u64 next = _next.load(std::memory_order_relaxed);
    for(;;) {
        // Stop if a newer job replaced ours, or if no chunks are left
        const u32 begin = u32(next);
        if((next & ~u64(0xFFFFFFFF)) != tag || begin >= job.count) {
            return;
        }
        // Claim [begin, end) only if nobody moved _next meanwhile; on failure, next is reloaded
        const u32 end = std::min(job.count - begin, job.grain) + begin;
        if(!_next.compare_exchange_weak(next, tag | end, std::memory_order_relaxed)) {
            continue;
        }

#if defined(NEBULA_POOL_CALL_PER_ITEM)
        for(u32 i = begin; i != end; ++i) {
            (*job.target)(i);
        }
#elif defined(NEBULA_POOL_CALL_TARGET)
        (*job.target)(begin, end);
#else
        job.fn(job.ctx, begin, end);
#endif

        // acq_rel makes our results visible to the caller; the last chunk wakes it
        if(_done.fetch_add(end - begin, std::memory_order_acq_rel) + (end - begin) == job.count) {
            _done.notify_one();
        }
        next = _next.load(std::memory_order_relaxed);
    }
}

void ThreadPool::workerLoop() {
    u32 lastJob = 0;
    for(;;) {
        // Optional: poll for a while first, trading CPU time for a faster start
        if(_spinUs) {
            const auto spinEnd = std::chrono::steady_clock::now() + std::chrono::microseconds(_spinUs);
            while(_latestJob.load(std::memory_order_relaxed) == lastJob && std::chrono::steady_clock::now() < spinEnd) {
                cpuRelax();
            }
        }

        Job job;
        {
            std::unique_lock lock(_mutex);
            // Sleep without using CPU until a new job or shutdown
            _workCv.wait(lock, [&] { return _stop || _job.id != lastJob; });
            if(_stop) {
                return; // Returning ends the thread cleanly
            }
            job = _job; // Our own copy: run() may publish the next job while we work
        }
        lastJob = job.id;

        // No waiting after this: if the job is already over, drain() just returns
        drain(job);
    }
}

#ifdef NEBULA_POOL_CALL_TARGET
void ThreadPool::run(u32 count, u32 grain, const NEBULA_POOL_CALL_TARGET* target) {
#else
void ThreadPool::run(u32 count, u32 grain, void (*fn)(void*, u32, u32), void* ctx) {
#endif
    Job job;
    {
        // Publish the job under the lock so workers copy it whole
        std::lock_guard lock(_mutex);
#ifdef NEBULA_POOL_CALL_TARGET
        job = Job{ target, count, grain, _job.id + 1 };
#else
        job = Job{ fn, ctx, count, grain, _job.id + 1 };
#endif
        _job = job;
        _done.store(0, std::memory_order_relaxed);
        _next.store(u64(job.id) << 32, std::memory_order_relaxed);
        _latestJob.store(job.id, std::memory_order_relaxed);
    }

    // Wake one worker per extra chunk, not all of them
    const u32 chunks = (count + grain - 1) / grain;
    const u32 wake = std::min(chunks - 1, workerCount());
    for(u32 i = 0; i != wake; ++i) {
        _workCv.notify_one();
    }

    drain(job); // The caller helps instead of sitting idle

    // Wait for the items, not the threads: a worker that wakes too late finds nothing to do
    for(u32 done = _done.load(std::memory_order_acquire); done != count; done = _done.load(std::memory_order_acquire)) {
        _done.wait(done, std::memory_order_acquire);
    }
}

}
