// Times one parallelFor contender on one job. bench/run_post.py runs it for every table of the blog post.
//
//   --mode      sequential, v1..v7, v3-spin200, v3-pause, v3-yield, openmp
//   --workload  lights     assigns point lights to clusters (--lights, --light-depth)
//               synthetic  computes for --cost-ns per item
//   --chunk     items per chunk. 0: the default, 16 for v2, v3 and openmp, and sized by cost for v4 and later
//
// Prints one line: samples,median_ns,p10_ns,p90_ns,busy_threads
// One contender per process, so that spinning workers cannot disturb another one.

#include "pools/pool_v1.h"
#include "pools/pool_v2.h"
#include "pools/pool_v3.h"
#include "pools/pool_v3_spin.h"
#include "pools/pool_v4.h"
#include "pools/pool_v5.h"
#include "pools/pool_v6.h"
#include "pools/pool_v7.h"

#include <glm/glm.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <string>
#include <thread>
#include <vector>

#ifdef NEBULA_BENCH_OPENMP
#include <omp.h>
#endif

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <sys/resource.h>
#endif

using namespace nebula;

namespace {

using Clock = std::chrono::steady_clock;

struct Options {
    std::string mode = "sequential";
    std::string workload = "lights";
    u32 count = 3456;
    u32 threads = std::max(1u, std::thread::hardware_concurrency()); // Including the caller
    u32 chunk = 0;
    u32 gapUs = 0; // The caller is busy for this long before each call, like the rest of a frame
    u32 samples = 400;
    u32 lights = 512;
    float lightDepthMin = 0.5f;
    float lightDepthMax = 120.0f;
    double costNs = 1000.0;
    double nsPerIteration = 0.0; // synthetic: result of a previous --calibrate 1, 0 to measure it now
    bool calibrate = false;
};

[[noreturn]] void fail(const std::string& message) {
    std::fprintf(stderr, "%s\n", message.c_str());
    std::exit(1);
}

Options parseOptions(int argc, char** argv) {
    Options opt;
    for(int i = 1; i < argc; i += 2) {
        const std::string key = argv[i];
        if(i + 1 == argc) {
            fail("Missing value for " + key);
        }
        const char* value = argv[i + 1];
        const u32 number = u32(std::strtoul(value, nullptr, 10));
        if(key == "--mode") {
            opt.mode = value;
        } else if(key == "--workload") {
            opt.workload = value;
        } else if(key == "--count") {
            opt.count = number;
        } else if(key == "--threads") {
            opt.threads = std::max(1u, number);
        } else if(key == "--chunk") {
            opt.chunk = number;
        } else if(key == "--gap-us") {
            opt.gapUs = number;
        } else if(key == "--samples") {
            opt.samples = std::max(1u, number);
        } else if(key == "--lights") {
            opt.lights = number;
        } else if(key == "--light-depth") {
            if(std::sscanf(value, "%f,%f", &opt.lightDepthMin, &opt.lightDepthMax) != 2) {
                fail("--light-depth takes min,max");
            }
        } else if(key == "--cost-ns") {
            opt.costNs = std::atof(value);
        } else if(key == "--ns-per-iteration") {
            opt.nsPerIteration = std::atof(value);
        } else if(key == "--calibrate") {
            opt.calibrate = number != 0;
        } else {
            fail("Unknown option " + key);
        }
    }
    return opt;
}

// --- Measure ---

double processCpuNs() {
#ifdef _WIN32
    FILETIME creation, exit, kernel, user;
    GetProcessTimes(GetCurrentProcess(), &creation, &exit, &kernel, &user);
    const auto ticks = [](FILETIME t) { return double((u64(t.dwHighDateTime) << 32) | t.dwLowDateTime); };
    return (ticks(kernel) + ticks(user)) * 100.0;
#else
    rusage usage = {};
    getrusage(RUSAGE_SELF, &usage);
    const auto ns = [](timeval t) { return double(t.tv_sec) * 1e9 + double(t.tv_usec) * 1e3; };
    return ns(usage.ru_utime) + ns(usage.ru_stime);
#endif
}

double elapsedNs(Clock::time_point begin) {
    return std::chrono::duration<double, std::nano>(Clock::now() - begin).count();
}

template<typename F>
void measure(const Options& opt, const F& call) {
    for(u32 i = 0; i != 20; ++i) {
        call();
    }

    std::vector<double> ns(opt.samples);
    const double cpuBegin = processCpuNs();
    const auto begin = Clock::now();
    for(double& sample : ns) {
        if(opt.gapUs != 0) {
            const auto gapBegin = Clock::now();
            while(elapsedNs(gapBegin) < opt.gapUs * 1000.0) {
            }
        }
        const auto callBegin = Clock::now();
        call();
        sample = elapsedNs(callBegin);
    }
    const double busyThreads = (processCpuNs() - cpuBegin) / elapsedNs(begin);

    std::sort(ns.begin(), ns.end());
    const auto percentile = [&](double p) { return ns[size_t(p * double(ns.size() - 1))]; };
    std::printf("%u,%.0f,%.0f,%.0f,%.1f\n", opt.samples, percentile(0.5), percentile(0.1), percentile(0.9), busyThreads);
}

// Keeps the pool's cache lines apart from the job's variables, which are on the same stack.
// 128 because the CPU can prefetch cache lines in pairs.
template<typename Pool>
struct alignas(128) Isolated : Pool {
    using Pool::Pool;
};

// V4 and later size chunks by cost. A forced chunk size also turns the sequential cutoff off.
template<typename Pool, typename F>
void measureCostPool(const Options& opt, double itemCostNs, const F& fn) {
    Isolated<Pool> pool(opt.threads - 1);
    if(opt.chunk != 0) {
        measure(opt, [&] { pool.parallelFor(opt.count, fn, 1.0, 0.0, double(opt.chunk)); });
    } else {
        measure(opt, [&] { pool.parallelFor(opt.count, fn, itemCostNs); });
    }
}

template<typename F>
void run(const Options& opt, double itemCostNs, const F& fn) {
    const u32 workers = opt.threads - 1;
    const u32 chunk = opt.chunk != 0 ? opt.chunk : 16;
    const std::function<void(u32)> stdFn = fn; // Built once: only its calls are timed

    const auto spin = [&](u32 spinUs, bool yield) {
        Isolated<PoolV3Spin> pool(workers, spinUs, yield);
        measure(opt, [&] { pool.parallelFor(opt.count, stdFn, chunk); });
    };

    if(opt.mode == "sequential") {
        measure(opt, [&] {
            for(u32 i = 0; i != opt.count; ++i) {
                fn(i);
            }
        });
    } else if(opt.mode == "v1") {
        Isolated<PoolV1> pool(workers);
        measure(opt, [&] { pool.parallelFor(opt.count, stdFn); });
    } else if(opt.mode == "v2") {
        Isolated<PoolV2> pool(workers);
        measure(opt, [&] { pool.parallelFor(opt.count, stdFn, chunk); });
    } else if(opt.mode == "v3") {
        Isolated<PoolV3> pool(workers);
        measure(opt, [&] { pool.parallelFor(opt.count, stdFn, chunk); });
    } else if(opt.mode == "v3-spin200") {
        spin(200, false);
    } else if(opt.mode == "v3-pause") {
        spin(PoolV3Spin::spinForever, false);
    } else if(opt.mode == "v3-yield") {
        spin(PoolV3Spin::spinForever, true);
    } else if(opt.mode == "v4") {
        measureCostPool<PoolV4>(opt, itemCostNs, stdFn);
    } else if(opt.mode == "v5") {
        measureCostPool<PoolV5>(opt, itemCostNs, fn);
    } else if(opt.mode == "v6") {
        measureCostPool<PoolV6>(opt, itemCostNs, fn);
    } else if(opt.mode == "v7") {
        measureCostPool<PoolV7>(opt, itemCostNs, fn);
    } else if(opt.mode == "openmp") {
#ifdef NEBULA_BENCH_OPENMP
        omp_set_num_threads(int(opt.threads));
        measure(opt, [&] {
            #pragma omp parallel for schedule(dynamic, int(chunk))
            for(int i = 0; i < int(opt.count); ++i) {
                fn(u32(i));
            }
        });
#else
        fail("Built without OpenMP");
#endif
    } else {
        fail("Unknown mode " + opt.mode);
    }
}

// --- Clustered lights: find the lights that touch each cluster of the view frustum ---

struct ClusterBox {
    glm::vec3 min;
    glm::vec3 max;
};

constexpr u32 maxLightsPerCluster = 256;
constexpr float tanHalfFovY = 0.57735f;
constexpr float aspect = 16.0f / 9.0f;
constexpr float clusterNear = 0.1f;
constexpr float clusterFar = 1000.0f;
constexpr u32 tilesX = 16;
constexpr u32 tilesY = 9;
constexpr double lightTestNs = 1.3; // Measured on the i9-14900F

float sliceDepth(u32 z, u32 slices) {
    return clusterNear * std::pow(clusterFar / clusterNear, float(z) / float(slices));
}

std::vector<ClusterBox> makeClusters(u32 count, u32 slices) {
    std::vector<ClusterBox> clusters(count);
    for(u32 i = 0; i != count; ++i) {
        const u32 x = i % tilesX;
        const u32 y = (i / tilesX) % tilesY;
        const u32 z = i / (tilesX * tilesY);
        const float d0 = sliceDepth(z, slices);
        const float d1 = sliceDepth(z + 1, slices);

        const float x0 = (2.0f * float(x) / tilesX - 1.0f) * tanHalfFovY * aspect;
        const float x1 = (2.0f * float(x + 1) / tilesX - 1.0f) * tanHalfFovY * aspect;
        const float y0 = (2.0f * float(y) / tilesY - 1.0f) * tanHalfFovY;
        const float y1 = (2.0f * float(y + 1) / tilesY - 1.0f) * tanHalfFovY;

        clusters[i] = ClusterBox{
            glm::vec3(std::min(x0 * d0, x0 * d1), std::min(y0 * d0, y0 * d1), -d1),
            glm::vec3(std::max(x1 * d0, x1 * d1), std::max(y1 * d0, y1 * d1), -d0),
        };
    }
    return clusters;
}

std::vector<glm::vec4> makeLights(const Options& opt) {
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
    std::uniform_real_distribution<float> depth(opt.lightDepthMin, opt.lightDepthMax);
    std::uniform_real_distribution<float> radius(1.0f, 8.0f);

    std::vector<glm::vec4> lights(opt.lights);
    for(glm::vec4& light : lights) {
        const float d = depth(rng);
        light = glm::vec4(unit(rng) * tanHalfFovY * aspect * d, unit(rng) * tanHalfFovY * d, -d, radius(rng));
    }
    return lights;
}

void runLights(const Options& opt) {
    const u32 slices = (opt.count + tilesX * tilesY - 1) / (tilesX * tilesY);
    const std::vector<ClusterBox> clusters = makeClusters(opt.count, slices);
    const std::vector<glm::vec4> lights = makeLights(opt);

    // A cluster only tests the lights that reach its depth slice
    std::vector<std::vector<u32>> sliceLights(slices);
    for(u32 z = 0; z != slices; ++z) {
        for(u32 l = 0; l != opt.lights; ++l) {
            const float depth = -lights[l].z;
            const float radius = lights[l].w;
            if(depth - radius <= sliceDepth(z + 1, slices) && depth + radius >= sliceDepth(z, slices)) {
                sliceLights[z].push_back(l);
            }
        }
    }

    u64 tests = 0;
    for(u32 i = 0; i != opt.count; ++i) {
        tests += sliceLights[i / (tilesX * tilesY)].size();
    }

    std::vector<u32> lightCounts(opt.count);
    std::vector<u32> lightIndices(size_t(opt.count) * maxLightsPerCluster);
    run(opt, lightTestNs * double(tests) / double(opt.count), [&](u32 i) {
        const ClusterBox& box = clusters[i];
        u32* indices = &lightIndices[size_t(i) * maxLightsPerCluster];
        u32 n = 0;
        for(const u32 l : sliceLights[i / (tilesX * tilesY)]) {
            const glm::vec3 pos = glm::vec3(lights[l]);
            const float radius = lights[l].w;
            const glm::vec3 d = pos - glm::clamp(pos, box.min, box.max);
            if(glm::dot(d, d) <= radius * radius && n != maxLightsPerCluster) {
                indices[n++] = l;
            }
        }
        lightCounts[i] = n;
    });
}

// --- Synthetic: math only, with a chosen cost per item ---

// Not inlined, so an item costs the same in every contender
#ifdef _MSC_VER
__declspec(noinline)
#else
[[gnu::noinline]]
#endif
float burn(u32 iterations, float seed) {
    float a = seed;
    float b = seed + 1.0f;
    float c = seed + 2.0f;
    float d = seed + 3.0f;
    for(u32 k = 0; k != iterations; ++k) {
        a = a * 0.9999f + 0.5f;
        b = b * 0.9999f + 0.25f;
        c = c * 0.9999f + 0.125f;
        d = d * 0.9999f + 0.0625f;
    }
    return a + b + c + d;
}

double calibrateBurn() {
    constexpr u32 iterations = 20'000'000;
    double best = 1e30;
    volatile float sink = 0.0f;
    for(u32 i = 0; i != 5; ++i) {
        const auto begin = Clock::now();
        sink = sink + burn(iterations, float(i));
        best = std::min(best, elapsedNs(begin));
    }
    return best / iterations;
}

void runSynthetic(const Options& opt) {
    const double nsPerIteration = opt.nsPerIteration > 0.0 ? opt.nsPerIteration : calibrateBurn();
    const u32 iterations = u32(std::max(1.0, std::round(opt.costNs / nsPerIteration)));
    std::vector<float> results(opt.count);
    run(opt, opt.costNs, [&](u32 i) { results[i] = burn(iterations, float(i)); });
}

}

int main(int argc, char** argv) {
    const Options opt = parseOptions(argc, argv);
    if(opt.calibrate) {
        std::printf("%.4f\n", calibrateBurn());
    } else if(opt.workload == "lights") {
        runLights(opt);
    } else if(opt.workload == "synthetic") {
        runSynthetic(opt);
    } else {
        fail("Unknown workload " + opt.workload);
    }
    return 0;
}
