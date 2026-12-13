#include "ThreadPool.h"

#include <algorithm>
#include <cstdlib>

namespace nebula {

ThreadPool& ThreadPool::instance() {
    static ThreadPool pool; // Built on first use, destroyed at program exit
    return pool;
}

ThreadPool::ThreadPool() {
    const u32 hw = std::max(1u, std::thread::hardware_concurrency());
    u32 workerCount = hw - 1; // -1 because the calling thread also works
#ifdef NEBULA_POOL_WORKERS_FROM_ENV
    // Benchmarks only: NEBULA_POOL_WORKERS overrides the worker count
    if(const char* env = std::getenv("NEBULA_POOL_WORKERS")) {
        workerCount = u32(std::strtoul(env, nullptr, 10));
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
    // Workers may sleep on either condition variable: wake both
    _workCv.notify_all();
    _doneCv.notify_all();
    for(std::thread& worker : _workers) {
        worker.join(); // Wait for each workerLoop() to return
    }
}

void ThreadPool::drain() {
    for(;;) {
        // Atomically claim the next chunk; no two threads get the same
        const u32 begin = _next.fetch_add(_grain, std::memory_order_relaxed);
        if(begin >= _count) {
            return; // No chunks left
        }
        const u32 end = std::min(begin + _grain, _count);
        _fn(_ctx, begin, end);
    }
}

void ThreadPool::workerLoop() {
    for(;;) {
        u64 generation;
        {
            std::unique_lock lock(_mutex);
            // Sleep without using CPU until a job or shutdown
            _workCv.wait(lock, [this] { return _stop || _jobActive; });
            if(_stop) {
                return; // Returning ends the thread cleanly
            }
            generation = _generation; // Remember which job we joined
        }

        drain();

        // Check in; acq_rel makes our results visible to the last thread
        if(_remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            // Last to finish: mark the job done, wake the waiters
            std::lock_guard lock(_mutex);
            _jobActive = false;
            ++_generation;
            _doneCv.notify_all();
        } else {
            // Wait for our job's end
            std::unique_lock lock(_mutex);
            _doneCv.wait(lock, [this, generation] { return _generation != generation || _stop; });
            if(_stop) {
                return;
            }
        }
    }
}

void ThreadPool::run(u32 count, void (*fn)(void*, u32, u32), void* ctx) {
    const u32 threads = u32(_workers.size()) + 1; // Workers plus the calling thread
    // About 4 chunks per thread for balance, at least 32 items
    const u32 grain = std::max(32u, (count + threads * 4 - 1) / (threads * 4));

    {
        // Publish the job under the lock so workers see it whole
        std::lock_guard lock(_mutex);
        _fn = fn;
        _ctx = ctx;
        _count = count;
        _grain = grain;
        _next.store(0, std::memory_order_relaxed);
        _remaining.store(threads, std::memory_order_relaxed);
        _jobActive = true;
    }
    _workCv.notify_all(); // Wake the sleeping workers

    drain(); // The caller helps instead of sitting idle

    // Same check-in as the workers
    if(_remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        std::lock_guard lock(_mutex);
        _jobActive = false;
        ++_generation;
        _doneCv.notify_all();
        return;
    }

    // Wait until the last thread marks the job done
    std::unique_lock lock(_mutex);
    _doneCv.wait(lock, [this] { return !_jobActive; });
}

}
