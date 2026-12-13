#ifndef THREADPOOL_H
#define THREADPOOL_H

#include <utils.h>

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>

// Item count below which parallelFor runs a plain loop (benchmarks override it)
#ifndef NEBULA_POOL_MIN_PARALLEL
#define NEBULA_POOL_MIN_PARALLEL 64
#endif

namespace nebula {

// Persistent threads that split a loop across all cores
class ThreadPool : NonMovable {

    public:
        // Single shared pool, created on first call
        static ThreadPool& instance();

        ~ThreadPool();

        u32 workerCount() const { return u32(_workers.size()); } // Not counting the caller

        // Calls fn(i) for every i in [0, count), then returns
        template<typename F>
        void parallelFor(u32 count, F&& fn) {
            if(count == 0) {
                return;
            }
            // If the work is small, run it sequentially to avoid the overhead of threading
            constexpr u32 minParallel = NEBULA_POOL_MIN_PARALLEL;
            if(count < minParallel || _workers.empty()) {
                for(u32 i = 0; i != count; ++i) {
                    fn(i);
                }
                return;
            }

            // F is a reference type when fn is a named lambda: strip it
            using Fn = std::remove_reference_t<F>;

            // Thunk + void* erase fn's type: non-template run() can call it, no allocation
            auto thunk = [](void* ctx, u32 begin, u32 end) {
                Fn& f = *static_cast<Fn*>(ctx); // Cast the void* back to the real lambda type
                for(u32 i = begin; i != end; ++i) {
                    f(i);
                }
            };
            // Safe: run() blocks, so fn outlives the job; constness is restored in thunk
            run(count, thunk, const_cast<void*>(static_cast<const void*>(&fn)));
        }

    private:
        ThreadPool();

        void workerLoop(); // Each worker's body: sleep, work, wait, repeat
        void drain();      // Grab and process chunks until none are left
        void run(u32 count, void (*fn)(void*, u32, u32), void* ctx); // Start job, help, wait for all

        std::mutex _mutex;               // Protects the flags and job fields below
        std::condition_variable _workCv; // Rung when a job starts or the pool stops
        std::condition_variable _doneCv; // Rung when the last thread finishes the job

        // Current job description, written by run() under the lock
        void (*_fn)(void*, u32, u32) = nullptr; // The thunk
        void* _ctx = nullptr;                   // The user's lambda, as void*
        u32 _count = 0;                         // Number of indices to process
        u32 _grain = 64;                        // Chunk size a thread takes at once
        std::atomic<u32> _next{0};              // Next unclaimed index, like a ticket dispenser
        std::atomic<u32> _remaining{0};         // Threads not finished yet; last one ends job
        bool _jobActive = false;                // True while a job is running
        u64 _generation = 0;                    // Job counter, +1 each time a job ends
        bool _stop = false;                     // Set by the destructor to make workers exit

        std::vector<std::thread> _workers; // Worker threads; the caller is the extra one
};

// Shortcut that uses the global pool
template<typename F>
void parallelFor(u32 count, F&& fn) {
    ThreadPool::instance().parallelFor(count, std::forward<F>(fn));
}

}

#endif // THREADPOOL_H
