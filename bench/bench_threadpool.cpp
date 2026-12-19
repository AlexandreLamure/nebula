// Times parallelFor against a plain loop on nebula's frustum culling and light cluster loops.
// Prints one CSV row per (workload, mode, count) on stdout.
// --workload synthetic: items of a set cost (--cost-ns), all equal or front-heavy (--shape).
// --workload meshes: StaticMesh's bounding sphere, one item per mesh of a glTF file (--gltf).
// --modes picks the contenders: sequential, pool (nebula's), static (one equal slice per thread),
// static-peritem (same, fn called through a std::function per item),
// static-chunks (static-peritem plus chunks of exactly --grain items from a shared counter),
// typical (std::function queue with futures), openmp and openmp-static. Run OpenMP in its own process: its threads spin after each loop.
// Set NEBULA_POOL_WORKERS to change the pool's worker count (default: hw threads - 1),
// and NEBULA_POOL_SPIN_US to make idle workers poll that long before sleeping.

#include "gltf_meshes.h"
#include "static_pool.h"
#include "typical_pool.h"

#include <Camera.h>
#include <ThreadPool.h>
#include <geometry.h>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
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

// The only StaticMesh data culling reads
struct BenchMesh {
    Sphere boundingSphereMs;
};

// Same layout as SceneObject: transform, mesh and material pointers
struct BenchObject {
    glm::mat4 transform;
    std::shared_ptr<BenchMesh> mesh;
    std::shared_ptr<int> material;

    // Copy of SceneObject::computeBoundingSphereWs(), not inlined like the original
    [[gnu::noinline]] Sphere computeBoundingSphereWs() const {
        const Sphere& boundingSphereMs = mesh->boundingSphereMs;
        const glm::vec3 centerWs = transform * glm::vec4(boundingSphereMs._center, 1.0f);
        const glm::vec3 scaleWs = glm::vec3(glm::length(transform[0]), glm::length(transform[1]), glm::length(transform[2]));
        const float radiusWs = boundingSphereMs._radius * std::max(std::max(scaleWs.x, scaleWs.y), scaleWs.z);
        return Sphere(centerWs, radiusWs);
    }
};

struct Options {
    std::string workload = "cull"; // "cull", "lights" (cluster light assignment), "synthetic", "empty", "wake"
                                   // or "lightslices" (one thread: cost of each depth slice and of each static slice)
                                   // or "meshes" (bounding sphere per mesh of --gltf)
    std::vector<u32> counts = { 16, 32, 64, 128, 187, 256, 512, 1024, 1532, 2048, 4096, 8192, 16384, 65536, 262144, 1048576 };
    u32 gapUs = 1000;    // Sleep before each timed call, like the rest of a frame
    bool gapBusy = false; // Busy-wait the gap instead: the caller stays busy, only workers idle
    u32 minSamples = 50;
    u32 maxSamples = 2000;
    u32 budgetMs = 1500; // Stop sampling after this, once minSamples is reached
    u32 lights = 128;    // Point lights tested by each cluster in the "lights" workload
    u32 grain = 32;      // parallelFor's minGrain; 32 gives the same chunks as the first pool
    bool exactGrain = false; // typical and openmp: chunks of exactly --grain items, no 4-chunks-per-thread floor
    std::vector<std::string> modes = { "sequential", "pool" }; // Contenders to time
    double costNs = 1000.0;      // Synthetic job: cost of a normal item
    std::string shape = "even";  // Synthetic job: "even", or "front" (first 2% of items cost 50x)
    double grainNs = 0.0;        // If set, minGrain = enough items for this much work (cost-based grain)
    double cutoffNs = 0.0;       // If set, jobs with less work than this run as a plain loop
    std::vector<u32> parts = { 4, 32 }; // lightslices: thread counts of the equal splits to time
    std::string gltf;            // meshes: the scene to load
    bool sliceLists = false;     // lights: one light list per depth slice first, clusters test only their slice's list
    float lightDepthMin = 0.5f;  // lights: depth range the lights are placed in
    float lightDepthMax = 120.0f;
    double nsPerTest = 1.3;      // lights: the caller's cost estimate per light test, for --grain-ns and --cutoff-ns
    double nsPerVertex = 1.4;    // meshes: the caller's cost estimate per vertex, for --grain-ns and --cutoff-ns
};

struct Stats {
    u32 samples;
    double median;
    double p10;
    double p90;
    double min;
    double cpuNs;       // Process CPU time per call, all threads (spinning shows up here)
    double ctxSwitches; // Context switches per call, -1 if unknown
};

// CPU time used by the whole process so far, and context switches
struct CpuUsage {
    double ns;
    double ctxSwitches;
};

CpuUsage cpuUsage() {
#ifdef _WIN32
    FILETIME creation, exit, kernel, user;
    GetProcessTimes(GetCurrentProcess(), &creation, &exit, &kernel, &user);
    const auto ticks = [](FILETIME t) { return double((u64(t.dwHighDateTime) << 32) | t.dwLowDateTime); };
    return CpuUsage{ (ticks(kernel) + ticks(user)) * 100.0, -1.0 }; // FILETIME ticks are 100 ns
#else
    rusage usage = {};
    getrusage(RUSAGE_SELF, &usage);
    const auto ns = [](timeval t) { return double(t.tv_sec) * 1e9 + double(t.tv_usec) * 1e3; };
    return CpuUsage{ ns(usage.ru_utime) + ns(usage.ru_stime), double(usage.ru_nvcsw + usage.ru_nivcsw) };
#endif
}

// Random objects around a camera at the origin looking down -Z
std::vector<BenchObject> makeObjects(u32 count, std::mt19937& rng) {
    std::uniform_real_distribution<float> xy(-50.0f, 50.0f);
    std::uniform_real_distribution<float> z(-100.0f, 20.0f);
    std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
    std::uniform_real_distribution<float> scale(0.5f, 2.0f);
    std::uniform_real_distribution<float> radius(0.1f, 3.0f);

    // One heap block per mesh, shuffled so objects do not read them in memory order
    std::vector<std::shared_ptr<BenchMesh>> meshes(count);
    for(auto& mesh : meshes) {
        mesh = std::make_shared<BenchMesh>(BenchMesh{ Sphere(glm::vec3(unit(rng), unit(rng), unit(rng)), radius(rng)) });
    }
    std::shuffle(meshes.begin(), meshes.end(), rng);

    const auto material = std::make_shared<int>(0);
    std::vector<BenchObject> objects(count);
    for(u32 i = 0; i != count; ++i) {
        glm::vec3 axis(unit(rng), unit(rng), unit(rng));
        if(glm::dot(axis, axis) < 1e-4f) {
            axis = glm::vec3(0.0f, 1.0f, 0.0f);
        }
        glm::mat4 tr = glm::translate(glm::mat4(1.0f), glm::vec3(xy(rng), xy(rng), z(rng)));
        tr = glm::rotate(tr, unit(rng) * 3.14159f, glm::normalize(axis));
        tr = glm::scale(tr, glm::vec3(scale(rng)));
        objects[i] = BenchObject{ tr, meshes[i], material };
    }
    return objects;
}

// View-space box of one light cluster
struct ClusterBox {
    glm::vec3 min;
    glm::vec3 max;
};

// Lights a cluster can hold, as in Scene::prepareLightClusters()
constexpr u32 maxLightsPerCluster = 256;

// 60 degree vertical FOV, 16:9, depth slices from 0.1 to 1000 as in Scene.cpp
constexpr float tanHalfFovY = 0.57735f;
constexpr float aspect = 16.0f / 9.0f;
constexpr float clusterNear = 0.1f;
constexpr float clusterFar = 1000.0f;

constexpr u32 tilesX = 16;
constexpr u32 tilesY = 9;

// Depth slices for count clusters
u32 sliceCount(u32 count) {
    return (count + tilesX * tilesY - 1) / (tilesX * tilesY);
}

// Near depth of slice z: exponential, from clusterNear to clusterFar
float sliceDepth(u32 z, u32 slices) {
    return clusterNear * std::pow(clusterFar / clusterNear, float(z) / float(slices));
}

// Clusters as in clustered forward shading: 16x9 screen tiles times exponential depth slices.
// count is split into as many slices as needed.
std::vector<ClusterBox> makeClusters(u32 count) {
    const u32 slices = sliceCount(count);

    std::vector<ClusterBox> clusters(count);
    for(u32 i = 0; i != count; ++i) {
        const u32 x = i % tilesX;
        const u32 y = (i / tilesX) % tilesY;
        const u32 z = i / (tilesX * tilesY);
        const float d0 = sliceDepth(z, slices);
        const float d1 = sliceDepth(z + 1, slices);

        // Tile edges in NDC, scaled to view-space slopes
        const float x0 = (2.0f * float(x) / tilesX - 1.0f) * tanHalfFovY * aspect;
        const float x1 = (2.0f * float(x + 1) / tilesX - 1.0f) * tanHalfFovY * aspect;
        const float y0 = (2.0f * float(y) / tilesY - 1.0f) * tanHalfFovY;
        const float y1 = (2.0f * float(y + 1) / tilesY - 1.0f) * tanHalfFovY;

        // Tile sides go through the eye: the box spans the corners at both depths. View looks down -Z.
        clusters[i] = ClusterBox{
            glm::vec3(std::min(x0 * d0, x0 * d1), std::min(y0 * d0, y0 * d1), -d1),
            glm::vec3(std::max(x1 * d0, x1 * d1), std::max(y1 * d0, y1 * d1), -d0),
        };
    }
    return clusters;
}

// Point lights inside the view frustum: xyz = view-space position, w = radius
std::vector<glm::vec4> makeLights(u32 count, std::mt19937& rng, float depthMin, float depthMax) {
    std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
    std::uniform_real_distribution<float> depth(depthMin, depthMax);
    std::uniform_real_distribution<float> radius(1.0f, 8.0f);

    std::vector<glm::vec4> lights(count);
    for(glm::vec4& light : lights) {
        const float d = depth(rng);
        light = glm::vec4(unit(rng) * tanHalfFovY * aspect * d, unit(rng) * tanHalfFovY * d, -d, radius(rng));
    }
    return lights;
}

void waitGap(const Options& opt);

// Synthetic job: floating-point math with no memory traffic.
// 4 independent chains keep a core's FP units busy, so two hyper-threads cannot both run at full speed.
[[gnu::noinline]] float burn(u32 iterations, float seed) {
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

// Nanoseconds per burn() iteration on this machine, best of a few runs
double calibrateBurn() {
    using clock = std::chrono::steady_clock;
    constexpr u32 iterations = 20'000'000;
    double best = 1e30;
    volatile float sink = 0.0f;
    for(u32 run = 0; run != 5; ++run) {
        const auto t0 = clock::now();
        sink = sink + burn(iterations, float(run));
        best = std::min(best, std::chrono::duration<double, std::nano>(clock::now() - t0).count());
    }
    return best / iterations;
}

// Synthetic job shapes
constexpr u32 heavyFactor = 50;      // A heavy item costs this many normal ones
constexpr u32 heavyPerMille = 20;    // "front": the first 2% of items are heavy

u32 heavyCount(const Options& opt, u32 count) {
    return opt.shape == "front" ? std::max(1u, count * heavyPerMille / 1000) : 0;
}

template<typename F>
Stats measure(const Options& opt, F&& call) {
    using clock = std::chrono::steady_clock;

    // Warm up caches, page faults and the pool's threads
    for(u32 i = 0; i != 20; ++i) {
        call();
    }

    std::vector<double> ns;
    ns.reserve(opt.maxSamples);
    const CpuUsage cpuBefore = cpuUsage();
    const auto end = clock::now() + std::chrono::milliseconds(opt.budgetMs);
    while(ns.size() < opt.maxSamples && (ns.size() < opt.minSamples || clock::now() < end)) {
        waitGap(opt);
        const auto t0 = clock::now();
        call();
        const auto t1 = clock::now();
        ns.push_back(std::chrono::duration<double, std::nano>(t1 - t0).count());
    }
    const CpuUsage cpuAfter = cpuUsage();
    const double calls = double(ns.size());

    std::sort(ns.begin(), ns.end());
    const auto pct = [&](double p) { return ns[size_t(p * double(ns.size() - 1))]; };
    return Stats{ u32(ns.size()), pct(0.5), pct(0.1), pct(0.9), ns.front(),
        (cpuAfter.ns - cpuBefore.ns) / calls,
        cpuAfter.ctxSwitches < 0.0 ? -1.0 : (cpuAfter.ctxSwitches - cpuBefore.ctxSwitches) / calls };
}

void printRow(const Options& opt, const char* mode, u32 count, const Stats& s) {
    std::printf("%s,%s,%u,%u,%u,%u,%u,%.0f,%.0f,%.0f,%.0f,%.0f,%.1f\n",
        opt.workload.c_str(), mode, count, opt.gapUs, std::thread::hardware_concurrency(), ThreadPool::instance().workerCount(),
        s.samples, s.median, s.p10, s.p90, s.min, s.cpuNs, s.ctxSwitches);
    std::fflush(stdout);
}

// Busy-waits, so an item takes a known time whatever the CPU
void spinFor(std::chrono::nanoseconds duration) {
    const auto end = std::chrono::steady_clock::now() + duration;
    while(std::chrono::steady_clock::now() < end) {
    }
}

// The rest of the frame, between two calls
void waitGap(const Options& opt) {
    if(opt.gapUs == 0) {
        return;
    }
    if(opt.gapBusy) {
        spinFor(std::chrono::microseconds(opt.gapUs));
    } else {
        std::this_thread::sleep_for(std::chrono::microseconds(opt.gapUs));
    }
}

// When does each thread start working, after parallelFor is called?
// Prints, for the 1st, 2nd, ... thread to start, its delay over many calls.
void runWake(const Options& opt) {
    using clock = std::chrono::steady_clock;
    const u32 threads = ThreadPool::instance().workerCount() + 1;
    // 64 items of 5 us per thread: enough chunks for every worker, even late ones
    const u32 count = 64 * threads;

    static std::atomic<u32> callId{0};
    static std::atomic<u32> arrivals{0};
    std::vector<double> startNs(threads);
    clock::time_point t0;

    const auto item = [&](u32) {
        thread_local u32 seenCall = ~0u;
        const u32 call = callId.load(std::memory_order_relaxed);
        if(seenCall != call) {
            // First item this thread runs in this call: record its delay
            seenCall = call;
            const u32 slot = arrivals.fetch_add(1, std::memory_order_relaxed);
            startNs[slot] = std::chrono::duration<double, std::nano>(clock::now() - t0).count();
        }
        spinFor(std::chrono::microseconds(5));
    };

    // delays[rank] = delay of the rank-th thread to start, one entry per call it started in
    std::vector<std::vector<double>> delays(threads);
    std::vector<u32> callsPerRank(threads, 0);
    u32 calls = 0;

    const auto end = clock::now() + std::chrono::milliseconds(opt.budgetMs);
    for(u32 i = 0; i != 20 + opt.maxSamples && (calls < opt.minSamples || clock::now() < end); ++i) {
        waitGap(opt);
        callId.fetch_add(1, std::memory_order_relaxed);
        arrivals.store(0, std::memory_order_relaxed);
        t0 = clock::now();
        parallelFor(count, item, opt.grain);
        if(i < 20) {
            continue; // Warm-up
        }
        ++calls;
        const u32 started = arrivals.load(std::memory_order_relaxed);
        std::sort(startNs.begin(), startNs.begin() + started);
        for(u32 r = 0; r != started; ++r) {
            delays[r].push_back(startNs[r]);
        }
    }

    std::printf("workload,rank,gap_us,hw_threads,workers,calls,started_calls,median_ns,p10_ns,p90_ns,min_ns\n");
    for(u32 r = 0; r != threads; ++r) {
        std::vector<double>& d = delays[r];
        if(d.empty()) {
            std::printf("wake,%u,%u,%u,%u,%u,0,,,,\n", r + 1, opt.gapUs, std::thread::hardware_concurrency(), threads - 1, calls);
            continue;
        }
        std::sort(d.begin(), d.end());
        const auto pct = [&](double p) { return d[size_t(p * double(d.size() - 1))]; };
        std::printf("wake,%u,%u,%u,%u,%u,%u,%.0f,%.0f,%.0f,%.0f\n", r + 1, opt.gapUs, std::thread::hardware_concurrency(),
            threads - 1, calls, u32(d.size()), pct(0.5), pct(0.1), pct(0.9), d.front());
    }
}

bool hasMode(const Options& opt, const char* mode) {
    return std::find(opt.modes.begin(), opt.modes.end(), mode) != opt.modes.end();
}

// Same chunk size as ThreadPool::parallelFor, so every contender gets the same chunks
u32 chunkGrain(const Options& opt, u32 count) {
    const u32 minGrain = opt.grain;
    if(opt.exactGrain) {
        return std::max(minGrain, 1u); // Like NEBULA_POOL_GRAIN for the pool
    }
    const u32 threads = ThreadPool::instance().workerCount() + 1;
    return std::max(std::max(minGrain, 1u), (count + threads * 4 - 1) / (threads * 4));
}

// Built on first use only, so its threads do not exist in other runs
TypicalPool& typicalPool() {
    // As many threads as the pool plus its caller; here the caller only waits
    static TypicalPool pool(ThreadPool::instance().workerCount() + 1);
    return pool;
}

// Built on first use only, so its threads do not exist in other runs
StaticPool& staticPool() {
    // Same workers as the pool; the caller takes slice 0
    static StaticPool pool(ThreadPool::instance().workerCount());
    return pool;
}

// The caller's estimate for the synthetic job: the average cost of an item
double averageCostNs(const Options& opt, u32 count) {
    const double heavy = double(heavyCount(opt, count));
    return opt.costNs * (double(count) + heavy * (heavyFactor - 1)) / double(count);
}

// The minGrain the pool gets: --grain, or enough items for --grain-ns of work
u32 minGrainFor(const Options& opt, u32 count) {
    if(opt.grainNs <= 0.0) {
        return opt.grain;
    }
    return u32(std::max(1.0, std::ceil(opt.grainNs / averageCostNs(opt, count))));
}

// --cutoff-ns: too little work to be worth waking anyone
bool belowCutoff(const Options& opt, u32 count) {
    return opt.cutoffNs > 0.0 && double(count) * averageCostNs(opt, count) < opt.cutoffNs;
}

// Times fn(i) for i in [0, count) with every contender in --modes
template<typename F>
void runModes(const Options& opt, u32 count, const F& fn) {
    if(hasMode(opt, "sequential")) {
        printRow(opt, "sequential", count, measure(opt, [&] {
            for(u32 i = 0; i != count; ++i) {
                fn(i);
            }
        }));
    }
    if(hasMode(opt, "pool")) {
        const bool inline_ = belowCutoff(opt, count);
        printRow(opt, "pool", count, measure(opt, [&] {
            if(inline_) {
                // What the pool does below its cutoff: a plain loop
                for(u32 i = 0; i != count; ++i) {
                    fn(i);
                }
            } else {
                parallelFor(count, fn, minGrainFor(opt, count));
            }
        }));
    }
    if(hasMode(opt, "static")) {
        printRow(opt, "static", count, measure(opt, [&] { staticPool().parallelFor(count, fn); }));
    }
    if(hasMode(opt, "static-peritem")) {
        const std::function<void(u32)> each = fn;
        printRow(opt, "static-peritem", count, measure(opt, [&] { staticPool().parallelForPerItem(count, each); }));
    }
    if(hasMode(opt, "static-chunks")) {
        const std::function<void(u32)> each = fn;
        printRow(opt, "static-chunks", count, measure(opt, [&] { staticPool().parallelForChunksPerItem(count, opt.grain, each); }));
    }
    if(hasMode(opt, "typical")) {
        const u32 grain = chunkGrain(opt, count);
        printRow(opt, "typical", count, measure(opt, [&] { typicalParallelFor(typicalPool(), count, grain, fn); }));
    }
    if(hasMode(opt, "openmp")) {
#ifdef NEBULA_BENCH_OPENMP
        const int grain = int(chunkGrain(opt, count));
        // OMP_WAIT_POLICY=passive makes idle threads sleep at once instead of spinning
        const char* policy = std::getenv("OMP_WAIT_POLICY");
        const bool passive = policy && (std::strcmp(policy, "passive") == 0 || std::strcmp(policy, "PASSIVE") == 0);
        printRow(opt, passive ? "openmp-passive" : "openmp", count, measure(opt, [&] {
            // Threads take grain items at a time, like the pool's chunks
            #pragma omp parallel for schedule(dynamic, grain)
            for(int i = 0; i < int(count); ++i) {
                fn(u32(i));
            }
        }));
#else
        std::fprintf(stderr, "Built without OpenMP\n");
        std::exit(1);
#endif
    }
    if(hasMode(opt, "openmp-static")) {
#ifdef NEBULA_BENCH_OPENMP
        printRow(opt, "openmp-static", count, measure(opt, [&] {
            // One equal slice per thread, like StaticPool
            #pragma omp parallel for schedule(static)
            for(int i = 0; i < int(count); ++i) {
                fn(u32(i));
            }
        }));
#else
        std::fprintf(stderr, "Built without OpenMP\n");
        std::exit(1);
#endif
    }
}

std::vector<std::string> parseModes(const char* arg) {
    std::vector<std::string> modes;
    std::string mode;
    for(const char* p = arg; ; ++p) {
        if(*p == ',' || *p == '\0') {
            modes.push_back(mode);
            mode.clear();
            if(*p == '\0') {
                break;
            }
        } else {
            mode += *p;
        }
    }
    return modes;
}

std::vector<u32> parseCounts(const char* arg) {
    std::vector<u32> counts;
    for(const char* p = arg; *p; ) {
        char* next = nullptr;
        counts.push_back(u32(std::strtoul(p, &next, 10)));
        p = (*next == ',') ? next + 1 : next;
    }
    return counts;
}

Options parseOptions(int argc, char** argv) {
    Options opt;
    for(int i = 1; i + 1 < argc; i += 2) {
        const std::string key = argv[i];
        const char* value = argv[i + 1];
        if(key == "--workload") {
            opt.workload = value;
        } else if(key == "--counts") {
            opt.counts = parseCounts(value);
        } else if(key == "--gap-us") {
            opt.gapUs = u32(std::atoi(value));
        } else if(key == "--max-samples") {
            opt.maxSamples = u32(std::atoi(value));
        } else if(key == "--budget-ms") {
            opt.budgetMs = u32(std::atoi(value));
        } else if(key == "--lights") {
            opt.lights = u32(std::atoi(value));
        } else if(key == "--gap-busy") {
            opt.gapBusy = std::atoi(value) != 0;
        } else if(key == "--grain") {
            opt.grain = u32(std::atoi(value));
        } else if(key == "--exact-grain") {
            opt.exactGrain = std::atoi(value) != 0;
        } else if(key == "--cost-ns") {
            opt.costNs = std::atof(value);
        } else if(key == "--shape") {
            opt.shape = value;
        } else if(key == "--cutoff-ns") {
            opt.cutoffNs = std::atof(value);
        } else if(key == "--grain-ns") {
            opt.grainNs = std::atof(value);
        } else if(key == "--slice-lists") {
            opt.sliceLists = std::atoi(value) != 0;
        } else if(key == "--ns-per-test") {
            opt.nsPerTest = std::atof(value);
        } else if(key == "--ns-per-vertex") {
            opt.nsPerVertex = std::atof(value);
        } else if(key == "--light-depth") {
            if(std::sscanf(value, "%f,%f", &opt.lightDepthMin, &opt.lightDepthMax) != 2) {
                std::fprintf(stderr, "--light-depth takes min,max\n");
                std::exit(1);
            }
        } else if(key == "--gltf") {
            opt.gltf = value;
        } else if(key == "--parts") {
            opt.parts = parseCounts(value);
        } else if(key == "--modes") {
            opt.modes = parseModes(value);
        } else {
            std::fprintf(stderr, "Unknown option %s\n", key.c_str());
            std::exit(1);
        }
    }
    return opt;
}

// Bounding sphere of every mesh of a glTF file, one mesh per item.
// Meshes differ in vertex count, so the job is uneven.
void runMeshes(const Options& opt) {
    const std::vector<std::vector<glm::vec3>> meshes = loadGltfMeshes(opt.gltf);
    if(meshes.empty()) {
        std::exit(1);
    }
    const u32 count = u32(meshes.size());

    // How uneven: vertex counts, and the equal split's limit if time follows vertex count
    std::vector<u64> sizes;
    u64 total = 0;
    for(const std::vector<glm::vec3>& mesh : meshes) {
        sizes.push_back(mesh.size());
        total += mesh.size();
    }
    std::vector<u64> sorted = sizes;
    std::sort(sorted.begin(), sorted.end());
    u64 top = 0; // Vertices in the largest 1% of meshes
    for(u32 i = 0; i != std::max(1u, count / 100); ++i) {
        top += sorted[count - 1 - i];
    }
    std::fprintf(stderr, "%u meshes, %llu vertices: min %llu, median %llu, max %llu; largest 1%% hold %.0f%%\n", count,
        (unsigned long long)total, (unsigned long long)sorted.front(), (unsigned long long)sorted[count / 2],
        (unsigned long long)sorted.back(), 100.0 * double(top) / double(total));
    std::vector<u32> threadCounts = { ThreadPool::instance().workerCount() + 1 };
    for(const u32 threads : { 4u, 32u }) {
        if(threads != threadCounts[0]) {
            threadCounts.push_back(threads); // Also the i7's and i9's thread counts
        }
    }
    for(const u32 threads : threadCounts) {
        u64 slowest = 0; // Same slices as StaticPool
        for(u32 k = 0; k != threads; ++k) {
            u64 slice = 0;
            for(u32 i = u32(u64(count) * k / threads); i != u32(u64(count) * (k + 1) / threads); ++i) {
                slice += sizes[i];
            }
            slowest = std::max(slowest, slice);
        }
        std::fprintf(stderr, "equal split on %u threads: at most %.2fx (biggest slice %.0f%% of the vertices)\n",
            threads, double(total) / double(slowest), 100.0 * double(slowest) / double(total));
    }

    std::vector<Sphere> spheres(count);
    // Same math as StaticMesh's constructor, on positions only: with full 60-byte
    // vertices, the job is limited by memory bandwidth (3.0x at most on the i9), not by the split
    const auto sphere = [&](u32 i) {
        const std::vector<glm::vec3>& positions = meshes[i];
        glm::vec3 center(0.0f);
        for(const glm::vec3& position : positions) {
            center += position;
        }
        center /= float(positions.size());
        float radius = 0.0f;
        for(const glm::vec3& position : positions) {
            radius = std::max(radius, glm::distance(position, center));
        }
        spheres[i] = Sphere(center, radius * 1.001f); // Small safety margin
    };
    Options estimated = opt;
    estimated.shape = "even";
    estimated.costNs = opt.nsPerVertex * double(total) / double(count);
    runModes(estimated, count, sphere);

    // Also keeps the compiler from dropping the work
    float sum = 0.0f;
    for(const Sphere& s : spheres) {
        sum += s._radius;
    }
    std::fprintf(stderr, "sum of radii %.1f\n", double(sum));
}

// Light assignment of clusters [begin, end) on this thread; returns the lights found
u64 assignLights(const std::vector<ClusterBox>& clusters, const std::vector<glm::vec4>& lights,
    std::vector<u32>& scratch, u32 begin, u32 end) {
    u64 found = 0;
    for(u32 i = begin; i != end; ++i) {
        const ClusterBox& box = clusters[i];
        u32* indices = &scratch[size_t(i) * maxLightsPerCluster];
        u32 n = 0;
        for(const glm::vec4& light : lights) {
            const glm::vec3 pos = glm::vec3(light);
            const glm::vec3 d = pos - glm::clamp(pos, box.min, box.max);
            if(glm::dot(d, d) <= light.w * light.w && n != maxLightsPerCluster) {
                indices[n++] = u32(&light - lights.data());
            }
        }
        found += n;
    }
    return found;
}

// Is the light job uneven? Times, on one thread, each depth slice and each slice of
// an equal split into --parts threads. The slowest slice bounds the static pool.
void runLightSlices(const Options& opt, u32 count, const std::vector<glm::vec4>& lights) {
    const std::vector<ClusterBox> clusters = makeClusters(count);
    std::vector<u32> scratch(size_t(count) * maxLightsPerCluster);
    constexpr u32 tiles = 16 * 9;

    const auto timeRange = [&](const char* split, u32 part, u32 begin, u32 end) {
        u64 found = 0;
        Options once = opt;
        once.gapUs = 0; // Back to back: no other thread runs
        const Stats s = measure(once, [&] { found = assignLights(clusters, lights, scratch, begin, end); });
        std::printf("lightslices,%s,%u,%u,%u,%u,%u,%.0f,%.0f,%.0f,%.2f\n", split, part, begin, end, count,
            opt.lights, s.median, s.p10, s.p90, double(found) / double(end - begin));
        std::fflush(stdout);
    };

    for(u32 z = 0; z * tiles < count; ++z) {
        timeRange("depth", z, z * tiles, std::min(count, (z + 1) * tiles));
    }
    for(const u32 parts : opt.parts) {
        char split[32];
        std::snprintf(split, sizeof(split), "static%u", parts);
        for(u32 k = 0; k != parts; ++k) {
            timeRange(split, k, u32(u64(count) * k / parts), u32(u64(count) * (k + 1) / parts));
        }
    }
}

}

int main(int argc, char** argv) {
    const Options opt = parseOptions(argc, argv);

#ifdef NEBULA_BENCH_OPENMP
    // Same thread count as the pool plus its caller
    omp_set_num_threads(int(ThreadPool::instance().workerCount() + 1));
#endif

    if(opt.workload == "wake") {
        runWake(opt);
        return 0;
    }

    Camera camera;
    camera.setView(glm::lookAt(glm::vec3(0.0f), glm::vec3(0.0f, 0.0f, -1.0f), glm::vec3(0.0f, 1.0f, 0.0f)));
    const Frustum frustum = camera.buildFrustum();

    std::mt19937 rng(42);

    // Same lights for every cluster count, from their own seed
    std::mt19937 lightRng(7);
    const std::vector<glm::vec4> lights = makeLights(opt.lights, lightRng, opt.lightDepthMin, opt.lightDepthMax);
    const u32 lightCount = u32(lights.size());

    if(opt.workload == "lightslices") {
        std::printf("workload,split,part,begin,end,count,lights,median_ns,p10_ns,p90_ns,lights_per_cluster\n");
    } else {
        std::printf("workload,mode,count,gap_us,hw_threads,workers,samples,median_ns,p10_ns,p90_ns,min_ns,cpu_ns,ctx_switches\n");
    }
    // Synthetic job: iterations of burn() per normal item, from this machine's speed
    u32 burnIterations = 0;
    if(opt.workload == "synthetic") {
        const double nsPerIteration = calibrateBurn();
        burnIterations = u32(std::max(0.0, std::round(opt.costNs / nsPerIteration)));
        std::fprintf(stderr, "burn: %.3f ns per iteration, %u per item\n", nsPerIteration, burnIterations);
    }

    if(opt.workload == "meshes") {
        runMeshes(opt); // One job: the file sets the item count
        return 0;
    }

    for(const u32 count : opt.counts) {
        if(opt.workload == "synthetic") {
            const u32 heavy = heavyCount(opt, count);
            std::vector<float> results(count);
            const auto item = [&](u32 i) {
                const u32 iterations = i < heavy ? burnIterations * heavyFactor : burnIterations;
                results[i] = burn(iterations, float(i));
            };
            runModes(opt, count, item);
            continue;
        }

        if(opt.workload == "lightslices") {
            runLightSlices(opt, count, lights);
            continue;
        }

        if(opt.workload == "lights") {
            const std::vector<ClusterBox> clusters = makeClusters(count);
            std::vector<u32> lightCounts(count);
            std::vector<u32> lightScratch(size_t(count) * maxLightsPerCluster);

            // Same body as the parallelFor in Scene::prepareLightClusters()
            const auto assign = [&](u32 i) {
                const ClusterBox& box = clusters[i];
                u32* indices = &lightScratch[size_t(i) * maxLightsPerCluster];
                u32 n = 0;
                for(u32 l = 0; l != lightCount; ++l) {
                    const glm::vec3 pos = glm::vec3(lights[l]);
                    const float radius = lights[l].w;
                    const glm::vec3 d = pos - glm::clamp(pos, box.min, box.max);
                    if(glm::dot(d, d) <= radius * radius && n != maxLightsPerCluster) {
                        indices[n++] = l;
                    }
                }
                lightCounts[i] = n;
            };

            // --slice-lists: lights whose depth range reaches each slice, built before the parallelFor
            const u32 slices = sliceCount(count);
            std::vector<std::vector<u32>> sliceLights(slices);
            const auto buildSliceLists = [&] {
                for(u32 z = 0; z != slices; ++z) {
                    const float d0 = sliceDepth(z, slices);
                    const float d1 = sliceDepth(z + 1, slices);
                    std::vector<u32>& list = sliceLights[z];
                    list.clear();
                    for(u32 l = 0; l != lightCount; ++l) {
                        const float depth = -lights[l].z; // View looks down -Z
                        if(depth - lights[l].w <= d1 && depth + lights[l].w >= d0) {
                            list.push_back(l);
                        }
                    }
                }
            };
            // Same body, testing only the lights of the cluster's slice
            const auto assignSliced = [&](u32 i) {
                const ClusterBox& box = clusters[i];
                const std::vector<u32>& candidates = sliceLights[i / (tilesX * tilesY)];
                u32* indices = &lightScratch[size_t(i) * maxLightsPerCluster];
                u32 n = 0;
                for(const u32 l : candidates) {
                    const glm::vec3 pos = glm::vec3(lights[l]);
                    const float radius = lights[l].w;
                    const glm::vec3 d = pos - glm::clamp(pos, box.min, box.max);
                    if(glm::dot(d, d) <= radius * radius && n != maxLightsPerCluster) {
                        indices[n++] = l;
                    }
                }
                lightCounts[i] = n;
            };

            if(opt.sliceLists) {
                Options once = opt;
                once.gapUs = 0;
                const Stats build = measure(once, buildSliceLists);

                // Same lists as the full test, or the pre-filter is wrong
                std::vector<u32> full(count);
                for(u32 i = 0; i != count; ++i) {
                    assign(i);
                    full[i] = lightCounts[i];
                }
                u64 tests = 0;
                std::vector<u64> cost(count); // Light tests per cluster: its cost
                for(u32 i = 0; i != count; ++i) {
                    assignSliced(i);
                    if(lightCounts[i] != full[i]) {
                        std::fprintf(stderr, "cluster %u: %u lights with slice lists, %u without\n", i, lightCounts[i], full[i]);
                        std::exit(1);
                    }
                    cost[i] = sliceLights[i / (tilesX * tilesY)].size();
                    tests += cost[i];
                }
                std::fprintf(stderr, "slice lists: built in %.1f us on one thread; %llu light tests instead of %llu (%.1f%%)\n",
                    build.median / 1e3, (unsigned long long)tests, (unsigned long long)u64(count) * lightCount,
                    100.0 * double(tests) / (double(count) * lightCount));
                std::fprintf(stderr, "lights per slice:");
                for(const std::vector<u32>& list : sliceLights) {
                    std::fprintf(stderr, " %zu", list.size());
                }
                std::fprintf(stderr, "\n");
                // Equal split's limit if a cluster costs its light tests (same slices as StaticPool)
                for(const u32 threads : { ThreadPool::instance().workerCount() + 1, 4u }) {
                    u64 slowest = 0;
                    for(u32 k = 0; k != threads; ++k) {
                        u64 slice = 0;
                        for(u32 i = u32(u64(count) * k / threads); i != u32(u64(count) * (k + 1) / threads); ++i) {
                            slice += cost[i];
                        }
                        slowest = std::max(slowest, slice);
                    }
                    std::fprintf(stderr, "equal split on %u threads: at most %.2fx (biggest slice %.0f%% of the tests)\n",
                        threads, double(tests) / double(std::max<u64>(slowest, 1)), 100.0 * double(slowest) / double(std::max<u64>(tests, 1)));
                }
                // --grain-ns and --cutoff-ns: the caller estimates a cluster's cost from its light tests
                Options estimated = opt;
                estimated.shape = "even";
                estimated.costNs = opt.nsPerTest * double(tests) / double(count);
                runModes(estimated, count, assignSliced);
            } else {
                Options estimated = opt;
                estimated.shape = "even";
                estimated.costNs = opt.nsPerTest * double(lightCount);
                runModes(estimated, count, assign);
            }

            // Also keeps the compiler from dropping the work
            u64 total = 0;
            u32 full = 0;
            for(const u32 n : lightCounts) {
                total += n;
                full += n == maxLightsPerCluster ? 1u : 0u;
            }
            std::fprintf(stderr, "count %u: %.1f lights per cluster, %u full\n", count, double(total) / count, full);
            continue;
        }

        const std::vector<BenchObject> objects = makeObjects(count, rng);
        std::vector<Sphere> boundsWs(count);
        std::vector<u8> visible(count);

        // Same body as the parallelFor in Scene::prepareObjects()
        const auto cull = [&](u32 i) {
            boundsWs[i] = objects[i].computeBoundingSphereWs();
            visible[i] = frustumSphereIntersection(frustum, boundsWs[i]) ? 1u : 0u;
        };
        const auto empty = [](u32) {};

        if(opt.workload == "cull") {
            runModes(opt, count, cull);

            // Also keeps the compiler from dropping the work
            u32 visibleCount = 0;
            for(const u8 v : visible) {
                visibleCount += v;
            }
            std::fprintf(stderr, "count %u: %.0f%% visible\n", count, 100.0 * visibleCount / count);
        } else {
            runModes(opt, count, empty);
        }
    }

    return 0;
}
