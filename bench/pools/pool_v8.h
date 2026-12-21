// Act 3 (Card 10): PoolV8 — Cache-line alignment (alignas(64)).
// Builds on PoolV7: places hot shared atomics (_epoch, _next, _remaining) on separate 64-byte
// cache lines to eliminate false sharing under high contention.

#ifndef POOL_V8_H
#define POOL_V8_H

#include <utils.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <thread>
#include <vector>

#ifndef NEBULA_OPT_CUTOFF_NS
#define NEBULA_OPT_CUTOFF_NS 50000.0
#endif

#ifndef NEBULA_OPT_CHUNK_NS
#define NEBULA_OPT_CHUNK_NS 1000.0
#endif

namespace nebula {

class PoolV8 : NonMovable {

    public:
        explicit PoolV8(u32 workers) {
            for(u32 i = 0; i != workers; ++i) {
                _workers.emplace_back([this] { workerLoop(); });
            }
        }

        ~PoolV8() {
            _stop.store(true, std::memory_order_release);
            _epoch.fetch_add(1, std::memory_order_release);
            _epoch.notify_all();
            for(std::thread& worker : _workers) {
                worker.join();
            }
        }

        template<typename F>
        void parallelFor(u32 count, const F& fn, double itemCostNs,
            double cutoffNs = NEBULA_OPT_CUTOFF_NS, double targetChunkNs = NEBULA_OPT_CHUNK_NS) {
            if(count == 0) {
                return;
            }
            if(itemCostNs > 0.0 && double(count) * itemCostNs < cutoffNs) {
                for(u32 i = 0; i != count; ++i) {
                    fn(i);
                }
                return;
            }
            const u32 chunkSize = itemCostNs > 0.0
                ? u32(std::max(1.0, std::ceil(targetChunkNs / itemCostNs)))
                : 16u;
            const auto thunk = [](const void* ctx, u32 begin, u32 end) {
                const F& f = *static_cast<const F*>(ctx);
                for(u32 i = begin; i != end; ++i) {
                    f(i);
                }
            };
            dispatch(count, &fn, thunk, chunkSize);
        }

    private:
        using ChunkFn = void(*)(const void*, u32, u32);
        static constexpr u32 slotMask = 63;

        struct Job {
            u64 first = 0;
            u32 count = 0;
            u32 chunkSize = 1;
            const void* ctx = nullptr;
            ChunkFn chunkFn = nullptr;
        };

        void dispatch(u32 count, const void* ctx, ChunkFn chunkFn, u32 chunkSize) {
            chunkSize = std::max(1u, chunkSize);
            const u32 wake = std::min(u32(_workers.size()), (count - 1) / chunkSize);
            const Job job{ _next.load(std::memory_order_relaxed), count, chunkSize, ctx, chunkFn };
            _remaining.store(count, std::memory_order_relaxed);

            const u32 epoch = _epoch.load(std::memory_order_relaxed) + 1;
            _slots[epoch & slotMask] = job;
            _epoch.store(epoch, std::memory_order_release);

            if(wake == _workers.size() && wake != 0) {
                _epoch.notify_all();
            } else {
                for(u32 i = 0; i != wake; ++i) {
                    _epoch.notify_one();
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
                job.chunkFn(job.ctx, begin, begin + size);
                if(_remaining.fetch_sub(size, std::memory_order_acq_rel) == size) {
                    _remaining.notify_one();
                    return;
                }
                next = _next.load(std::memory_order_relaxed);
            }
        }

        void workerLoop() {
            u32 seen = 0;
            for(;;) {
                _epoch.wait(seen, std::memory_order_acquire);
                if(_stop.load(std::memory_order_acquire)) {
                    return;
                }
                seen = _epoch.load(std::memory_order_acquire);
                const Job job = _slots[seen & slotMask];
                if(job.chunkFn) {
                    runChunks(job);
                }
            }
        }

        std::atomic<bool> _stop{false};
        alignas(64) std::atomic<u32> _epoch{0};
        alignas(64) std::atomic<u64> _next{0};
        alignas(64) std::atomic<u32> _remaining{0};
        Job _slots[slotMask + 1];
        std::vector<std::thread> _workers;
};

}

#endif // POOL_V8_H
