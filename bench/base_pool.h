// Benchmark baseline: one equal slice per thread, including the caller.

#ifndef BASE_POOL_H
#define BASE_POOL_H

#include <utils.h>

#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace nebula {

class BasePool : NonMovable {

    public:
        // The caller takes slice 0.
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

        // Calls fn(i) for every i in [0, count), then returns.
        void parallelFor(u32 count, const std::function<void(u32)>& fn) {
            {
                std::lock_guard lock(_mutex);
                _fn = &fn;
                _count = count;
                ++_jobId;
                _busy = u32(_workers.size());
            }
            _workCv.notify_all(); // Wake every worker

            runSlice(0);

            std::unique_lock lock(_mutex);
            _doneCv.wait(lock, [this] { return _busy == 0; });
        }

    private:
        void runSlice(u32 slice) const {
            const u32 begin = u32(u64(_count) * slice / _threads);
            const u32 end = u32(u64(_count) * (slice + 1) / _threads);
            const auto& fn = *_fn;
            for(u32 i = begin; i != end; ++i) {
                fn(i);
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

                runSlice(slice);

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
        u64 _jobId = 0;                  // +1 per job, so a worker runs each job once
        u32 _busy = 0;                   // Workers still on the current job
        bool _stop = false;
        std::vector<std::thread> _workers;
};

}

#endif // BASE_POOL_H
