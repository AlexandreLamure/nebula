// V4: the caller gives the cost of an item. Tiny jobs run inline, and chunks are sized by time.

#ifndef POOL_V4_H
#define POOL_V4_H

#include <utils.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace nebula {

class PoolV4 : NonMovable {

    public:
        explicit PoolV4(u32 workers) {
            for(u32 i = 0; i != workers; ++i) {
                _workers.emplace_back([this] { workerLoop(); });
            }
        }

        ~PoolV4() {
            {
                std::lock_guard lock(_mutex);
                _stop = true;
            }
            _work.notify_all();
            for(std::thread& worker : _workers) {
                worker.join();
            }
        }

        void parallelFor(u32 count, const std::function<void(u32)>& fn, double itemCostNs,
            double cutoffNs = 50000.0, double targetChunkNs = 1000.0) {
            if(count == 0) {
                return;
            }
            // Waking workers costs more than such a small job
            if(itemCostNs > 0.0 && double(count) * itemCostNs < cutoffNs) {
                for(u32 i = 0; i != count; ++i) {
                    fn(i);
                }
                return;
            }
            const u32 chunkSize = itemCostNs > 0.0
                ? u32(std::max(1.0, std::ceil(targetChunkNs / itemCostNs)))
                : 16u;
            dispatch(count, fn, chunkSize);
        }

    private:
        struct Job {
            u64 first;
            u32 count;
            u32 chunkSize;
        };

        void dispatch(u32 count, const std::function<void(u32)>& fn, u32 chunkSize) {
            chunkSize = std::max(1u, chunkSize);
            const u32 wake = std::min(u32(_workers.size()), (count - 1) / chunkSize);
            const Job job{ _next.load(std::memory_order_relaxed), count, chunkSize };
            {
                std::lock_guard lock(_mutex);
                _job = job;
                _fn = &fn;
                _remaining.store(count, std::memory_order_relaxed);
                _tickets = wake;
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

        void runChunks(const Job& job) {
            u64 next = _next.load(std::memory_order_relaxed);
            while(next - job.first < job.count) {
                const u32 begin = u32(next - job.first);
                const u32 size = std::min(job.chunkSize, job.count - begin);
                if(!_next.compare_exchange_weak(next, next + size, std::memory_order_relaxed)) {
                    continue;
                }
                const auto& fn = *_fn;
                for(u32 i = begin; i != begin + size; ++i) {
                    fn(i);
                }
                if(_remaining.fetch_sub(size, std::memory_order_acq_rel) == size) {
                    _remaining.notify_one();
                    return;
                }
                next = _next.load(std::memory_order_relaxed);
            }
        }

        void workerLoop() {
            for(;;) {
                Job job;
                {
                    std::unique_lock lock(_mutex);
                    _work.wait(lock, [this] {
                        return _stop || (_tickets != 0 && _next.load(std::memory_order_relaxed) - _job.first < _job.count);
                    });
                    if(_stop) {
                        return;
                    }
                    --_tickets;
                    job = _job;
                }
                runChunks(job);
            }
        }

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

#endif // POOL_V4_H
