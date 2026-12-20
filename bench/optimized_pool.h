// Chapter 1: the caller and workers claim chunks instead of fixed slices.

#ifndef OPTIMIZED_POOL_H
#define OPTIMIZED_POOL_H

#include <utils.h>

#include <algorithm>
#include <atomic>
#include <barrier>
#include <functional>
#include <thread>
#include <vector>

#ifndef NEBULA_OPT_CHUNK_SIZE
#define NEBULA_OPT_CHUNK_SIZE 16
#endif

namespace nebula {

class OptimizedPool : NonMovable {

    public:
        explicit OptimizedPool(u32 workers) : _start(workers + 1), _done(workers + 1) {
            for(u32 i = 0; i != workers; ++i) {
                _workers.emplace_back([this] { workerLoop(); });
            }
        }

        ~OptimizedPool() {
            _fn = nullptr;
            _start.arrive_and_wait();
            for(std::thread& worker : _workers) {
                worker.join();
            }
        }

        // One caller at a time. The barriers publish the job and protect fn's lifetime.
        void parallelFor(u32 count, const std::function<void(u32)>& fn, u32 chunkSize = NEBULA_OPT_CHUNK_SIZE) {
            _fn = &fn;
            _count = count;
            _chunkSize = std::max(1u, chunkSize);
            _next.store(0, std::memory_order_relaxed);

            _start.arrive_and_wait();
            runChunks();
            _done.arrive_and_wait();
        }

    private:
        void runChunks() {
            const auto& fn = *_fn;
            for(;;) {
                // Only the claim must be atomic. Use 64 bits so overshooting count cannot wrap back to zero.
                const u64 begin = _next.fetch_add(_chunkSize, std::memory_order_relaxed);
                if(begin >= _count) {
                    return;
                }
                const u32 end = u32(std::min<u64>(begin + _chunkSize, _count));
                for(u32 i = u32(begin); i != end; ++i) {
                    fn(i);
                }
            }
        }

        void workerLoop() {
            for(;;) {
                _start.arrive_and_wait();
                if(!_fn) {
                    return;
                }
                runChunks();
                _done.arrive_and_wait();
            }
        }

        std::barrier<> _start;
        std::barrier<> _done;
        const std::function<void(u32)>* _fn = nullptr;
        u32 _count = 0;
        u32 _chunkSize = 0;
        std::atomic<u64> _next{0};
        std::vector<std::thread> _workers;
};

}

#endif // OPTIMIZED_POOL_H
