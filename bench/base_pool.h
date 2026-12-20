// Benchmark baseline: one equal slice per thread, including the caller.

#ifndef BASE_POOL_H
#define BASE_POOL_H

#include <utils.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace nebula {

class BasePool : NonMovable {

    public:
        // workers threads plus the caller, which takes slice 0
        explicit BasePool(u32 workers) : _threads(workers + 1) {
            for(u32 i = 0; i != workers; ++i) {
                _workers.emplace_back([this, i] { workerLoop(i + 1); });
            }
        }

        ~BasePool() {
            {
                std::lock_guard lock(_mutex);
                _stop = true;
            }
            _workCv.notify_all();
            for(std::thread& worker : _workers) {
                worker.join();
            }
        }

        // Calls fn(i) for every i in [0, count), then returns
        void parallelFor(u32 count, const std::function<void(u32)>& fn) {
            start(count, fn, 0);
        }

        // Benchmark variant: take chunks from a shared counter instead of equal slices
        void parallelForChunksPerItem(u32 count, u32 grain, const std::function<void(u32)>& fn) {
            start(count, fn, std::max(grain, 1u));
        }

    private:
        // Publishes the job, does the caller's part, waits for every worker
        void start(u32 count, const std::function<void(u32)>& fn, u32 grain) {
            {
                std::lock_guard lock(_mutex);
                _fn = &fn;
                _count = count;
                _grain = grain;
                ++_jobId;
                _busy = u32(_workers.size());
                _next.store(0, std::memory_order_relaxed);
            }
            _workCv.notify_all(); // Wake every worker

            runPart(0); // The caller works too

            std::unique_lock lock(_mutex);
            _doneCv.wait(lock, [this] { return _busy == 0; });
        }

        void runPart(u32 slice) {
            const auto& fn = *_fn;
            if(_grain == 0) {
                const u32 begin = u32(u64(_count) * slice / _threads);
                const u32 end = u32(u64(_count) * (slice + 1) / _threads);
                for(u32 i = begin; i != end; ++i) {
                    fn(i);
                }
                return;
            }

            for(;;) {
                const u32 begin = _next.fetch_add(_grain, std::memory_order_relaxed);
                if(begin >= _count) {
                    return;
                }
                const u32 end = begin + std::min(_count - begin, _grain);
                for(u32 i = begin; i != end; ++i) {
                    fn(i);
                }
            }
        }

        void workerLoop(u32 slice) {
            u64 seenJob = 0;
            for(;;) {
                {
                    std::unique_lock lock(_mutex);
                    _workCv.wait(lock, [&] { return _stop || _jobId != seenJob; });
                    if(_stop) {
                        return;
                    }
                    seenJob = _jobId;
                }

                runPart(slice);

                std::lock_guard lock(_mutex);
                if(--_busy == 0) {
                    _doneCv.notify_one(); // Last worker done: wake the caller
                }
            }
        }

        const u32 _threads;              // Workers plus the caller
        std::mutex _mutex;
        std::condition_variable _workCv; // Rung when a job starts or the pool stops
        std::condition_variable _doneCv; // Rung when the last worker finishes
        // One caller at a time; these stay valid until every worker finishes.
        const std::function<void(u32)>* _fn = nullptr;
        u32 _count = 0;
        u32 _grain = 0;                  // Zero selects equal slices
        u64 _jobId = 0;                  // +1 per job, so a worker runs each job once
        u32 _busy = 0;                   // Workers still on the current job
        bool _stop = false;
        std::atomic<u32> _next{0};       // First item no thread has taken yet (chunks only)
        std::vector<std::thread> _workers;
};

}

#endif // BASE_POOL_H
