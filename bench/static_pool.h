// The simplest pool: every thread gets one equal slice of the items.
// No shared counter, no chunks. Used as a baseline by bench_threadpool.

#ifndef STATIC_POOL_H
#define STATIC_POOL_H

#include <utils.h>

#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace nebula {

class StaticPool : NonMovable {

    public:
        // workers threads plus the caller, which takes slice 0
        explicit StaticPool(u32 workers) : _threads(workers + 1) {
            for(u32 i = 0; i != workers; ++i) {
                _workers.emplace_back([this, i] { workerLoop(i + 1); });
            }
        }

        ~StaticPool() {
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
        template<typename F>
        void parallelFor(u32 count, const F& fn) {
            start(Job{ &callRange<F>, &fn, count });
        }

        // Same, but calls fn through a std::function once per item: nothing can be inlined
        void parallelForPerItem(u32 count, const std::function<void(u32)>& fn) {
            start(Job{ &callEach, &fn, count });
        }

    private:
        using RangeFn = void (*)(const void* fn, u32 begin, u32 end);

        // Calls fn(i) for i in [begin, end); F is the real lambda type
        template<typename F>
        static void callRange(const void* fn, u32 begin, u32 end) {
            const F& f = *static_cast<const F*>(fn);
            for(u32 i = begin; i != end; ++i) {
                f(i);
            }
        }

        // One indirect call per item
        static void callEach(const void* fn, u32 begin, u32 end) {
            const std::function<void(u32)>& f = *static_cast<const std::function<void(u32)>*>(fn);
            for(u32 i = begin; i != end; ++i) {
                f(i);
            }
        }

        struct Job {
            RangeFn callRange = nullptr;
            const void* fn = nullptr;
            u32 count = 0;
        };

        // Publishes the job, runs slice 0, waits for every worker
        void start(const Job& newJob) {
            {
                std::lock_guard lock(_mutex);
                _job = newJob;
                ++_jobId;
                _busy = u32(_workers.size());
            }
            _workCv.notify_all(); // Every thread owns a slice: wake them all

            runSlice(_job, 0); // The caller does its own slice

            // Wait for every worker: nobody else can do its slice
            std::unique_lock lock(_mutex);
            _doneCv.wait(lock, [this] { return _busy == 0; });
        }

        // Slice k of n: items [count * k / n, count * (k + 1) / n)
        void runSlice(const Job& job, u32 slice) const {
            const u32 begin = u32(u64(job.count) * slice / _threads);
            const u32 end = u32(u64(job.count) * (slice + 1) / _threads);
            job.callRange(job.fn, begin, end);
        }

        void workerLoop(u32 slice) {
            u64 seenJob = 0;
            for(;;) {
                Job job;
                {
                    std::unique_lock lock(_mutex);
                    _workCv.wait(lock, [&] { return _stop || _jobId != seenJob; });
                    if(_stop) {
                        return;
                    }
                    seenJob = _jobId;
                    job = _job;
                }

                runSlice(job, slice);

                std::lock_guard lock(_mutex);
                if(--_busy == 0) {
                    _doneCv.notify_one(); // Last worker done: wake the caller
                }
            }
        }

        const u32 _threads;              // Workers plus the caller
        std::mutex _mutex;               // Protects everything below
        std::condition_variable _workCv; // Rung when a job starts or the pool stops
        std::condition_variable _doneCv; // Rung when the last worker finishes
        Job _job;
        u64 _jobId = 0;                  // +1 per job, so a worker runs each job once
        u32 _busy = 0;                   // Workers still on the current job
        bool _stop = false;
        std::vector<std::thread> _workers;
};

}

#endif // STATIC_POOL_H
