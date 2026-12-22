// Act 3 (Card 10): PoolV8 — Cache-line alignment (alignas(64)).
// Builds on PoolV7: places hot shared atomics (_epoch, _next, _remaining) on separate 64-byte
// cache lines, away from the read-only job, to eliminate false sharing under high contention.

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
            _stop.store(true, std::memory_order_relaxed); // Published by _epoch.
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

        void dispatch(u32 count, const void* ctx, ChunkFn chunkFn, u32 chunkSize) {
            chunkSize = std::max(1u, chunkSize);
            const u32 wake = std::min(u32(_workers.size()), (count - 1) / chunkSize);
            // The previous job is done, so no thread reads these fields anymore.
            _first = _next.load(std::memory_order_relaxed);
            _ctx = ctx;
            _chunkFn = chunkFn;
            _chunkSize.store(chunkSize, std::memory_order_relaxed);
            _remaining.store(count, std::memory_order_relaxed);
            _end.store(_first + count, std::memory_order_release); // Publish: chunks can be claimed from here.
            _epoch.fetch_add(1, std::memory_order_release);

            if(wake == _workers.size() && wake != 0) {
                _epoch.notify_all();
            } else {
                for(u32 i = 0; i != wake; ++i) {
                    _epoch.notify_one();
                }
            }

            runChunks();
            u32 left = _remaining.load(std::memory_order_acquire);
            while(left != 0) {
                _remaining.wait(left, std::memory_order_relaxed);
                left = _remaining.load(std::memory_order_acquire);
            }
        }

        void runChunks() {
            // Jobs occupy consecutive ranges of one cursor, and a job starts only once the previous one
            // is done. So if the claim succeeds, end is the current job's, even for a late worker.
            const u64 end = _end.load(std::memory_order_acquire);
            const u32 chunkSize = _chunkSize.load(std::memory_order_relaxed);
            u64 next = _next.load(std::memory_order_relaxed);
            while(next < end) {
                const u32 size = u32(std::min<u64>(chunkSize, end - next));
                if(!_next.compare_exchange_weak(next, next + size, std::memory_order_relaxed)) {
                    continue;
                }

                // The job cannot end before our chunk does: its fields are safe to read.
                const u32 begin = u32(next - _first);
                _chunkFn(_ctx, begin, begin + size);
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
                // Load the epoch before _stop: seeing the last epoch guarantees seeing _stop.
                seen = _epoch.load(std::memory_order_acquire);
                if(_stop.load(std::memory_order_relaxed)) {
                    return;
                }
                runChunks();
            }
        }

        alignas(64) std::atomic<u32> _epoch{0};
        alignas(64) std::atomic<u64> _next{0};
        alignas(64) std::atomic<u32> _remaining{0};

        // Current job. The caller writes it between jobs. _end and _chunkSize are atomic
        // because a late worker can read them at that time.
        alignas(64) std::atomic<u64> _end{0};
        std::atomic<u32> _chunkSize{1};
        std::atomic<bool> _stop{false};
        u64 _first = 0;
        const void* _ctx = nullptr;
        ChunkFn _chunkFn = nullptr;

        std::vector<std::thread> _workers;
};

}

#endif // POOL_V8_H
