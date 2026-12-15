// The thread pool most tutorials show: a queue of std::function tasks,
// one std::future per task. Used as a baseline by bench_threadpool.

#ifndef TYPICAL_POOL_H
#define TYPICAL_POOL_H

#include <utils.h>

#include <algorithm>
#include <condition_variable>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>

namespace nebula {

class TypicalPool : NonMovable {

    public:
        explicit TypicalPool(u32 threads) {
            for(u32 i = 0; i != threads; ++i) {
                _workers.emplace_back([this] { workerLoop(); });
            }
        }

        ~TypicalPool() {
            {
                std::lock_guard lock(_mutex);
                _stop = true;
            }
            _cv.notify_all();
            for(std::thread& worker : _workers) {
                worker.join();
            }
        }

        // Queues a task, returns a future that is ready when it has run
        template<typename F>
        std::future<void> submit(F&& task) {
            // std::function must be copyable, so the packaged_task goes in a shared_ptr
            auto packaged = std::make_shared<std::packaged_task<void()>>(std::forward<F>(task));
            std::future<void> result = packaged->get_future();
            {
                std::lock_guard lock(_mutex);
                _tasks.emplace([packaged] { (*packaged)(); });
            }
            _cv.notify_one();
            return result;
        }

    private:
        void workerLoop() {
            for(;;) {
                std::function<void()> task;
                {
                    std::unique_lock lock(_mutex);
                    _cv.wait(lock, [this] { return _stop || !_tasks.empty(); });
                    if(_stop && _tasks.empty()) {
                        return;
                    }
                    task = std::move(_tasks.front());
                    _tasks.pop();
                }
                task();
            }
        }

        std::mutex _mutex;
        std::condition_variable _cv;
        std::queue<std::function<void()>> _tasks;
        bool _stop = false;
        std::vector<std::thread> _workers;
};

// parallelFor on top of it: one task per chunk, then wait for every future
template<typename F>
void typicalParallelFor(TypicalPool& pool, u32 count, u32 grain, const F& fn) {
    std::vector<std::future<void>> futures;
    for(u32 begin = 0; begin < count; begin += grain) {
        const u32 end = std::min(count, begin + grain);
        futures.push_back(pool.submit([&fn, begin, end] {
            for(u32 i = begin; i != end; ++i) {
                fn(i);
            }
        }));
    }
    for(std::future<void>& future : futures) {
        future.get();
    }
}

}

#endif // TYPICAL_POOL_H
