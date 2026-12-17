#ifndef THREADPOOL_H
#define THREADPOOL_H

#include <utils.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <functional>
#include <version>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>

// Benchmarks only: how workers call the user's function, instead of the thunk
//   NEBULA_POOL_CALL_STD_FUNCTION  std::function, called once per chunk
//   NEBULA_POOL_CALL_PER_ITEM      std::function, called once per item
//   NEBULA_POOL_CALL_FUNCTION_REF  C++26 std::function_ref, called once per chunk
#if defined(NEBULA_POOL_CALL_STD_FUNCTION)
#define NEBULA_POOL_CALL_TARGET std::function<void(u32, u32)>
#elif defined(NEBULA_POOL_CALL_PER_ITEM)
#define NEBULA_POOL_CALL_TARGET std::function<void(u32)>
#elif defined(NEBULA_POOL_CALL_FUNCTION_REF)
#if !defined(__cpp_lib_function_ref)
#error "This standard library has no std::function_ref"
#endif
#define NEBULA_POOL_CALL_TARGET std::function_ref<void(u32, u32) const>
#endif

// Benchmarks only: put the shared counters on their own cache lines
#ifdef NEBULA_POOL_ALIGN_COUNTERS
#define NEBULA_POOL_COUNTER_ALIGN alignas(64)
#else
#define NEBULA_POOL_COUNTER_ALIGN
#endif

namespace nebula {

// Persistent threads that split a loop across all cores
class ThreadPool : NonMovable {

    public:
        // Single shared pool, created on first call
        static ThreadPool& instance();

        ~ThreadPool();

        u32 workerCount() const { return u32(_workers.size()); } // Not counting the caller

        // Calls fn(i) for every i in [0, count), then returns.
        // minGrain: fewest items worth handing to another thread (raise it for cheap items)
        template<typename F>
        void parallelFor(u32 count, F&& fn, u32 minGrain = 64) {
            if(count == 0) {
                return;
            }
            // About 4 chunks per thread for balance, at least minGrain items each
            const u32 threads = workerCount() + 1;
            u32 grain = std::max(std::max(minGrain, 1u), (count + threads * 4 - 1) / (threads * 4));
#ifdef NEBULA_POOL_TUNING_FROM_ENV
            if(_fixedGrain != 0) {
                grain = _fixedGrain; // Benchmarks only: force the chunk size
            } else if(_grainIsMinGrain) {
                grain = std::max(minGrain, 1u); // Benchmarks only: no 4-chunks-per-thread floor
            }
#endif

            // A single chunk: waking a worker can only slow it down
            if(count <= grain || _workers.empty()) {
                for(u32 i = 0; i != count; ++i) {
                    fn(i);
                }
                return;
            }

#ifdef NEBULA_POOL_CALL_TARGET
            // Benchmarks only: the loop over a chunk, fn inlined in it
            const auto loop = [&fn](u32 begin, u32 end) {
                for(u32 i = begin; i != end; ++i) {
                    fn(i);
                }
            };
#if defined(NEBULA_POOL_CALL_PER_ITEM)
            const NEBULA_POOL_CALL_TARGET target = [&fn](u32 i) { fn(i); }; // drain() loops, one call per item
#else
            const NEBULA_POOL_CALL_TARGET target = loop;
#endif
            (void)loop;
            run(count, grain, &target); // target lives in this frame until run() returns
#else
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
            run(count, grain, thunk, const_cast<void*>(static_cast<const void*>(&fn)));
#endif
        }

    private:
        // Everything a thread needs to work on one job
        struct Job {
#ifdef NEBULA_POOL_CALL_TARGET
            const NEBULA_POOL_CALL_TARGET* target = nullptr; // Lives in parallelFor's frame
#else
            void (*fn)(void*, u32, u32) = nullptr; // The thunk
            void* ctx = nullptr;                   // The user's lambda, as void*
#endif
            u32 count = 0;                         // Number of indices to process
            u32 grain = 1;                         // Chunk size a thread takes at once
            u32 id = 0;                            // +1 per job, so stale threads can tell
        };

        ThreadPool();

        void workerLoop();          // Each worker's body: sleep, work, repeat
        void drain(const Job& job); // Grab and process chunks until none are left
#ifdef NEBULA_POOL_CALL_TARGET
        void run(u32 count, u32 grain, const NEBULA_POOL_CALL_TARGET* target);
#else
        void run(u32 count, u32 grain, void (*fn)(void*, u32, u32), void* ctx); // Start job, help, wait for items
#endif

        std::mutex _mutex;               // Protects _job and _stop
        std::condition_variable _workCv; // Rung when a job starts or the pool stops
        Job _job;                        // Current job, copied by each thread that joins
        bool _stop = false;              // Set by the destructor to make workers exit

        u32 _spinUs = 0;                   // Time a worker polls for a new job before sleeping
        std::atomic<u32> _latestJob{0};    // Copy of _job.id that spinning workers can read without the lock
#ifdef NEBULA_POOL_TUNING_FROM_ENV
        u32 _fixedGrain = 0;               // Chunk size forced by NEBULA_POOL_GRAIN, 0 = automatic
        bool _grainIsMinGrain = false;     // NEBULA_POOL_GRAIN=min: chunks of exactly minGrain items
#endif

        // Next unclaimed index (low 32 bits) tagged with the job id (high 32 bits),
        // so a thread still holding an old job cannot claim items of the new one
        NEBULA_POOL_COUNTER_ALIGN std::atomic<u64> _next{0};
        NEBULA_POOL_COUNTER_ALIGN std::atomic<u32> _done{0}; // Items finished; the job ends when it reaches count

        std::vector<std::thread> _workers; // Worker threads; the caller is the extra one
};

// Shortcut that uses the global pool
template<typename F>
void parallelFor(u32 count, F&& fn, u32 minGrain = 64) {
    ThreadPool::instance().parallelFor(count, std::forward<F>(fn), minGrain);
}

}

#endif // THREADPOOL_H
