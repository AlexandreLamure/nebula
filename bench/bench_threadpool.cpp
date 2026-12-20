// Benchmarks PoolV1, PoolV2, PoolV3, sequential, and OpenMP on the workloads from our blog post:
//   lights     Clustered forward shading with depth-slice light lists (--lights, --light-depth).
//   cull       Contiguous SoA frustum culling against Nebula's 5-plane Frustum.
//   particles  Contiguous SoA CPU particle update (gravity, drag, integration).
//   synthetic  Compute-bound FP math (--cost-ns, --shape even|front).
//
// Contenders (--modes): sequential, v1 (PoolV1), v2 (PoolV2), v3 (PoolV3), openmp.
// Set NEBULA_POOL_WORKERS to override worker count (default: hardware_concurrency - 1).
// Set OMP_WAIT_POLICY=passive or active when timing openmp.

#include "pools/pool_v1.h"
#include "pools/pool_v2.h"
#include "pools/pool_v3.h"

#include <Camera.h>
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

struct Options {
    std::string workload = "lights"; // "lights", "cull", "particles", "synthetic"
    std::vector<u32> counts = { 3456 };
    std::vector<std::string> modes = { "sequential", "v1", "v2", "v3" };
    u32 grain = NEBULA_OPT_CHUNK_SIZE; // Chunk size for v2, v3, openmp
    u32 gapUs = 0;                     // Gap before each timed call (us)
    bool gapBusy = true;               // Busy-wait gap (caller busy, workers idle)
    u32 minSamples = 50;
    u32 maxSamples = 400;
    u32 budgetMs = 2000;
    u32 lights = 512;                  // lights: point lights in the frustum
    float lightDepthMin = 0.5f;        // lights: depth range for light placement
    float lightDepthMax = 120.0f;
    double costNs = 1000.0;            // synthetic: cost of a normal item
    std::string shape = "even";        // synthetic: "even" or "front" (first 2% cost 50x)
};

struct Stats {
    u32 samples;
    double median;
    double p10;
    double p90;
    double min;
    double cpuNs;       // Process CPU time per call across all threads
    double ctxSwitches; // Context switches per call, -1 if unavailable
};

struct CpuUsage {
    double ns;
    double ctxSwitches;
};

u32 benchWorkerCount() {
    static const u32 count = [] {
        if(const char* env = std::getenv("NEBULA_POOL_WORKERS")) {
            return u32(std::strtoul(env, nullptr, 10));
        }
        return std::max(1u, std::thread::hardware_concurrency()) - 1;
    }();
    return count;
}

CpuUsage cpuUsage() {
#ifdef _WIN32
    FILETIME creation, exit, kernel, user;
    GetProcessTimes(GetCurrentProcess(), &creation, &exit, &kernel, &user);
    const auto ticks = [](FILETIME t) { return double((u64(t.dwHighDateTime) << 32) | t.dwLowDateTime); };
    return CpuUsage{ (ticks(kernel) + ticks(user)) * 100.0, -1.0 };
#else
    rusage usage = {};
    getrusage(RUSAGE_SELF, &usage);
    const auto ns = [](timeval t) { return double(t.tv_sec) * 1e9 + double(t.tv_usec) * 1e3; };
    return CpuUsage{ ns(usage.ru_utime) + ns(usage.ru_stime), double(usage.ru_nvcsw + usage.ru_nivcsw) };
#endif
}

void spinFor(std::chrono::nanoseconds duration) {
    const auto end = std::chrono::steady_clock::now() + duration;
    while(std::chrono::steady_clock::now() < end) {
    }
}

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

template<typename F>
Stats measure(const Options& opt, F&& call) {
    using clock = std::chrono::steady_clock;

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
    return Stats{
        u32(ns.size()), pct(0.5), pct(0.1), pct(0.9), ns.front(),
        (cpuAfter.ns - cpuBefore.ns) / calls,
        cpuAfter.ctxSwitches < 0.0 ? -1.0 : (cpuAfter.ctxSwitches - cpuBefore.ctxSwitches) / calls
    };
}

void printRow(const Options& opt, const char* mode, u32 count, const Stats& s) {
    std::printf("%s,%s,%u,%u,%u,%u,%u,%.0f,%.0f,%.0f,%.0f,%.0f,%.1f\n",
        opt.workload.c_str(), mode, count, opt.gapUs, std::thread::hardware_concurrency(), benchWorkerCount(),
        s.samples, s.median, s.p10, s.p90, s.min, s.cpuNs, s.ctxSwitches);
    std::fflush(stdout);
}

bool hasMode(const Options& opt, const char* mode) {
    return std::find(opt.modes.begin(), opt.modes.end(), mode) != opt.modes.end();
}

// One instance per contender, created only when selected.
template<typename Pool>
Pool& benchPool() {
    static Pool pool(benchWorkerCount());
    return pool;
}

template<typename F>
void runModes(const Options& opt, u32 count, const F& fn) {
    if(hasMode(opt, "sequential")) {
        printRow(opt, "sequential", count, measure(opt, [&] {
            for(u32 i = 0; i != count; ++i) {
                fn(i);
            }
        }));
    }
    if(hasMode(opt, "v1")) {
        const std::function<void(u32)> each = fn;
        printRow(opt, "v1", count, measure(opt, [&] { benchPool<PoolV1>().parallelFor(count, each); }));
    }
    if(hasMode(opt, "v2")) {
        const std::function<void(u32)> each = fn;
        printRow(opt, "v2", count, measure(opt, [&] { benchPool<PoolV2>().parallelFor(count, each, opt.grain); }));
    }
    if(hasMode(opt, "v3")) {
        const std::function<void(u32)> each = fn;
        printRow(opt, "v3", count, measure(opt, [&] { benchPool<PoolV3>().parallelFor(count, each, opt.grain); }));
    }
    if(hasMode(opt, "openmp")) {
#ifdef NEBULA_BENCH_OPENMP
        const int grain = int(std::max(1u, opt.grain));
        const char* policy = std::getenv("OMP_WAIT_POLICY");
        const bool passive = policy && (std::strcmp(policy, "passive") == 0 || std::strcmp(policy, "PASSIVE") == 0);
        printRow(opt, passive ? "openmp-passive" : "openmp", count, measure(opt, [&] {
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
}

// --- Clustered forward light assignment (depth-sliced) ---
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

u32 sliceCount(u32 count) {
    return (count + tilesX * tilesY - 1) / (tilesX * tilesY);
}

float sliceDepth(u32 z, u32 slices) {
    return clusterNear * std::pow(clusterFar / clusterNear, float(z) / float(slices));
}

std::vector<ClusterBox> makeClusters(u32 count) {
    const u32 slices = sliceCount(count);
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

// --- Synthetic FP compute workload ---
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

constexpr u32 heavyFactor = 50;
constexpr u32 heavyPerMille = 20;

u32 heavyCount(const Options& opt, u32 count) {
    return opt.shape == "front" ? std::max(1u, count * heavyPerMille / 1000) : 0;
}

// --- CLI parsing ---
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
        } else if(key == "--modes") {
            opt.modes = parseModes(value);
        } else if(key == "--grain") {
            opt.grain = u32(std::atoi(value));
        } else if(key == "--gap-us") {
            opt.gapUs = u32(std::atoi(value));
        } else if(key == "--gap-busy") {
            opt.gapBusy = std::atoi(value) != 0;
        } else if(key == "--max-samples") {
            opt.maxSamples = u32(std::atoi(value));
        } else if(key == "--budget-ms") {
            opt.budgetMs = u32(std::atoi(value));
        } else if(key == "--lights") {
            opt.lights = u32(std::atoi(value));
        } else if(key == "--light-depth") {
            if(std::sscanf(value, "%f,%f", &opt.lightDepthMin, &opt.lightDepthMax) != 2) {
                std::fprintf(stderr, "--light-depth takes min,max\n");
                std::exit(1);
            }
        } else if(key == "--cost-ns") {
            opt.costNs = std::atof(value);
        } else if(key == "--shape") {
            opt.shape = value;
        } else {
            std::fprintf(stderr, "Unknown option %s\n", key.c_str());
            std::exit(1);
        }
    }
    return opt;
}

}

int main(int argc, char** argv) {
    const Options opt = parseOptions(argc, argv);

#ifdef NEBULA_BENCH_OPENMP
    omp_set_num_threads(int(benchWorkerCount() + 1));
#endif

    std::printf("workload,mode,count,gap_us,hw_threads,workers,samples,median_ns,p10_ns,p90_ns,min_ns,cpu_ns,ctx_switches\n");

    u32 burnIterations = 0;
    if(opt.workload == "synthetic") {
        const double nsPerIteration = calibrateBurn();
        burnIterations = u32(std::max(0.0, std::round(opt.costNs / nsPerIteration)));
        std::fprintf(stderr, "burn: %.3f ns per iteration, %u per item\n", nsPerIteration, burnIterations);
    }

    Camera camera;
    camera.setView(glm::lookAt(glm::vec3(0.0f), glm::vec3(0.0f, 0.0f, -1.0f), glm::vec3(0.0f, 1.0f, 0.0f)));
    const Frustum frustum = camera.buildFrustum();

    std::mt19937 rng(42);
    std::mt19937 lightRng(7);
    const std::vector<glm::vec4> lights = makeLights(opt.lights, lightRng, opt.lightDepthMin, opt.lightDepthMax);

    for(const u32 count : opt.counts) {
        if(opt.workload == "lights") {
            const std::vector<ClusterBox> clusters = makeClusters(count);
            const u32 slices = sliceCount(count);
            std::vector<std::vector<u32>> sliceLights(slices);
            for(u32 z = 0; z != slices; ++z) {
                const float d0 = sliceDepth(z, slices);
                const float d1 = sliceDepth(z + 1, slices);
                for(u32 l = 0; l != opt.lights; ++l) {
                    const float depth = -lights[l].z;
                    if(depth - lights[l].w <= d1 && depth + lights[l].w >= d0) {
                        sliceLights[z].push_back(l);
                    }
                }
            }

            std::vector<u32> lightCounts(count);
            std::vector<u32> lightScratch(size_t(count) * maxLightsPerCluster);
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

            runModes(opt, count, assignSliced);

            u64 total = 0;
            for(const u32 n : lightCounts) {
                total += n;
            }
            std::fprintf(stderr, "count %u: %.1f lights per cluster\n", count, double(total) / count);
        } else if(opt.workload == "cull") {
            std::uniform_real_distribution<float> xy(-50.0f, 50.0f);
            std::uniform_real_distribution<float> z(-100.0f, 20.0f);
            std::uniform_real_distribution<float> rad(0.1f, 3.0f);
            std::vector<float> sx(count), sy(count), sz(count), sr(count);
            std::vector<u8> visible(count);
            for(u32 i = 0; i != count; ++i) {
                sx[i] = xy(rng);
                sy[i] = xy(rng);
                sz[i] = z(rng);
                sr[i] = rad(rng);
            }

            const glm::vec3 tip = frustum._tipPosition;
            const glm::vec3 n0 = frustum._nearNormal;
            const glm::vec3 n1 = frustum._bottomNormal;
            const glm::vec3 n2 = frustum._topNormal;
            const glm::vec3 n3 = frustum._leftNormal;
            const glm::vec3 n4 = frustum._rightNormal;

            const auto cullSoA = [&](u32 i) {
                const float vx = sx[i] - tip.x;
                const float vy = sy[i] - tip.y;
                const float vz = sz[i] - tip.z;
                const float r = sr[i];
                visible[i] =
                    ((vx * n0.x + vy * n0.y + vz * n0.z + r > 0.0f) ? 1u : 0u) &
                    ((vx * n1.x + vy * n1.y + vz * n1.z + r > 0.0f) ? 1u : 0u) &
                    ((vx * n2.x + vy * n2.y + vz * n2.z + r > 0.0f) ? 1u : 0u) &
                    ((vx * n3.x + vy * n3.y + vz * n3.z + r > 0.0f) ? 1u : 0u) &
                    ((vx * n4.x + vy * n4.y + vz * n4.z + r > 0.0f) ? 1u : 0u);
            };

            runModes(opt, count, cullSoA);

            u32 visibleCount = 0;
            for(const u8 v : visible) {
                visibleCount += v;
            }
            std::fprintf(stderr, "count %u: %.0f%% visible\n", count, 100.0 * visibleCount / count);
        } else if(opt.workload == "particles") {
            std::uniform_real_distribution<float> dist(-10.0f, 10.0f);
            std::vector<float> px(count), py(count), pz(count), vx(count), vy(count), vz(count), life(count);
            for(u32 i = 0; i != count; ++i) {
                px[i] = dist(rng); py[i] = dist(rng); pz[i] = dist(rng);
                vx[i] = dist(rng); vy[i] = dist(rng); vz[i] = dist(rng);
                life[i] = 10.0f;
            }
            constexpr float dt = 1.0f / 60.0f;
            constexpr float gravity = -9.81f;
            constexpr float drag = 0.995f;

            const auto updateSoA = [&](u32 i) {
                const float nvx = vx[i] * drag;
                const float nvy = (vy[i] + gravity * dt) * drag;
                const float nvz = vz[i] * drag;
                vx[i] = nvx; vy[i] = nvy; vz[i] = nvz;
                px[i] += nvx * dt; py[i] += nvy * dt; pz[i] += nvz * dt;
                life[i] -= dt;
            };

            runModes(opt, count, updateSoA);
            std::fprintf(stderr, "count %u: px[0]=%.3f\n", count, double(px[0]));
        } else if(opt.workload == "synthetic") {
            const u32 heavy = heavyCount(opt, count);
            std::vector<float> results(count);
            const auto item = [&](u32 i) {
                const u32 iterations = i < heavy ? burnIterations * heavyFactor : burnIterations;
                results[i] = burn(iterations, float(i));
            };
            runModes(opt, count, item);
            std::fprintf(stderr, "count %u: results[0]=%.3f\n", count, double(results[0]));
        } else {
            std::fprintf(stderr, "Unknown workload %s\n", opt.workload.c_str());
            return 1;
        }
    }

    return 0;
}
