// V3 variant: workers poll for the next job for a while before they sleep.

#ifndef POOL_V3_SPIN_H
#define POOL_V3_SPIN_H

#include <utils.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#include <immintrin.h>

namespace nebula {

class PoolV3Spin : NonMovable {

    public:
        static constexpr u32 spinForever = ~0u;

        // spinUs: how long a worker polls before sleeping. yield: poll with yield() instead of _mm_pause().
        PoolV3Spin(u32 workers, u32 spinUs, bool yield) : _spinUs(spinUs), _yield(yield) {
            for(u32 i = 0; i != workers; ++i) {
                _workers.emplace_back([this] { workerLoop(); });
            }
        }

        ~PoolV3Spin() {
            {
                std::lock_guard lock(_mutex);
                _stop = true;
                _jobId.fetch_add(1, std::memory_order_relaxed);
            }
            _work.notify_all();
            for(std::thread& worker : _workers) {
                worker.join();
            }
        }

        // One caller at a time. The caller takes part, so one chunk needs no worker.
        void parallelFor(u32 count, const std::function<void(u32)>& fn, u32 chunkSize = 16) {
            if(count == 0) {
                return;
            }
            chunkSize = std::max(1u, chunkSize);
            const u32 wake = std::min(u32(_workers.size()), (count - 1) / chunkSize);
            const Job job{ _next.load(std::memory_order_relaxed), count, chunkSize };
            {
                std::lock_guard lock(_mutex);
                _job = job;
                _fn = &fn;
                _remaining.store(count, std::memory_order_relaxed);
                _tickets = wake;
                _jobId.fetch_add(1, std::memory_order_relaxed);
            }
            if(wake == _workers.size() && wake != 0) {
                _work.notify_all();
            } else {
                for(u32 i = 0; i != wake; ++i) {
                    _work.notify_one();
                }
            }

            runChunks(job);
            u32 left = _remaining.load(std::memory_order_acquire);
            while(left != 0) {
                _remaining.wait(left, std::memory_order_relaxed);
                left = _remaining.load(std::memory_order_acquire);
            }
        }

    private:
        struct Job {
            u64 first;
            u32 count;
            u32 chunkSize;
        };

        void runChunks(const Job& job) {
            // Jobs occupy consecutive ranges of one cursor. Never reset it: a late
            // worker must stop at its own job's end, even if the next job has begun.
            u64 next = _next.load(std::memory_order_relaxed);
            while(next - job.first < job.count) {
                const u32 begin = u32(next - job.first);
                const u32 size = std::min(job.chunkSize, job.count - begin);
                if(!_next.compare_exchange_weak(next, next + size, std::memory_order_relaxed)) {
                    continue;
                }

                // Only a successful claim guarantees the callback is still alive.
                const auto& fn = *_fn;
                for(u32 i = begin; i != begin + size; ++i) {
                    fn(i);
                }

                // Publish this chunk's results. Only the last chunk wakes the caller.
                if(_remaining.fetch_sub(size, std::memory_order_acq_rel) == size) {
                    _remaining.notify_one();
                    return;
                }
                next = _next.load(std::memory_order_relaxed);
            }
        }

        // Returns false if no new job came in time.
        bool spin(u32 seen) const {
            using clock = std::chrono::steady_clock;
            const bool forever = _spinUs == spinForever;
            const auto end = clock::now() + std::chrono::microseconds(forever ? 0 : _spinUs);
            while(_jobId.load(std::memory_order_relaxed) == seen) {
                if(!forever && clock::now() >= end) {
                    return false;
                }
                if(_yield) {
                    std::this_thread::yield();
                } else {
                    _mm_pause();
                }
            }
            return true;
        }

        void workerLoop() {
            u32 seen = 0;
            for(;;) {
                const bool newJob = spin(seen);
                Job job;
                {
                    std::unique_lock lock(_mutex);
                    const auto ready = [this] {
                        return _stop || (_tickets != 0 && _next.load(std::memory_order_relaxed) - _job.first < _job.count);
                    };
                    if(!newJob) {
                        _work.wait(lock, ready);
                    }
                    seen = _jobId.load(std::memory_order_relaxed);
                    if(!ready()) {
                        continue; // Enough workers already joined: poll for the next job.
                    }
                    if(_stop) {
                        return;
                    }
                    --_tickets;
                    job = _job;
                }
                runChunks(job);
            }
        }

        const u32 _spinUs;
        const bool _yield;
        std::atomic<u32> _jobId{0};
        std::mutex _mutex;
        std::condition_variable _work;
        bool _stop = false;
        u32 _tickets = 0;
        Job _job{};
        const std::function<void(u32)>* _fn = nullptr;
        std::atomic<u64> _next{0};
        std::atomic<u32> _remaining{0};
        std::vector<std::thread> _workers;
};

}

#endif // POOL_V3_SPIN_H
