// Benchmark baseline: one equal slice per thread, including the caller.

#ifndef BASE_POOL_H
#define BASE_POOL_H

#include <utils.h>

#include <barrier>
#include <functional>
#include <thread>
#include <vector>

namespace nebula {

class BasePool : NonMovable {

    public:
        // The caller takes slice 0.
        explicit BasePool(u32 workers) : _threads(workers + 1), _start(_threads), _done(_threads) {
            for(u32 i = 0; i != workers; ++i) {
                _workers.emplace_back([this, i] { workerLoop(i + 1); });
            }
        }

        ~BasePool() {
            _fn = nullptr; // Release workers from the start barrier to exit.
            _start.arrive_and_wait();
            for(std::thread& worker : _workers) {
                worker.join();
            }
        }

        // Calls fn(i) for every i in [0, count), then returns.
        void parallelFor(u32 count, const std::function<void(u32)>& fn) {
            _fn = &fn;
            _count = count;

            _start.arrive_and_wait(); // Publish the job.
            runSlice(0);
            _done.arrive_and_wait(); // Wait for every slice.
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
            for(;;) {
                _start.arrive_and_wait();
                if(!_fn) {
                    return;
                }
                runSlice(slice);
                _done.arrive_and_wait();
            }
        }

        const u32 _threads; // Workers plus the caller
        std::barrier<> _start;
        std::barrier<> _done;
        // One caller at a time; these stay valid until every worker finishes.
        const std::function<void(u32)>* _fn = nullptr;
        u32 _count = 0;
        std::vector<std::thread> _workers;
};

}

#endif // BASE_POOL_H
