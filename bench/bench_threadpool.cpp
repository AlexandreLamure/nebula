// Times parallelFor against a plain loop on nebula's frustum culling loop.
// Prints one CSV row per (workload, mode, count) on stdout.
// Set NEBULA_POOL_WORKERS to change the pool's worker count (default: hw threads - 1).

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
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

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
    std::string workload = "cull"; // "cull", "lights" (cluster light assignment) or "empty"
    std::vector<u32> counts = { 16, 32, 64, 128, 187, 256, 512, 1024, 1532, 2048, 4096, 8192, 16384, 65536, 262144, 1048576 };
    u32 gapUs = 1000;    // Sleep before each timed call, like the rest of a frame
    u32 minSamples = 50;
    u32 maxSamples = 2000;
    u32 budgetMs = 1500; // Stop sampling after this, once minSamples is reached
    u32 lights = 128;    // Point lights tested by each cluster in the "lights" workload
};

struct Stats {
    u32 samples;
    double median;
    double p10;
    double p90;
    double min;
};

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

// Lights a cluster can hold, like a fixed-size light list in a clustered renderer
constexpr u32 maxLightsPerCluster = 64;

struct ClusterLights {
    u32 count;
    u16 indices[maxLightsPerCluster];
};

// 60 degree vertical FOV, 16:9, depth from 0.1 to 200
constexpr float tanHalfFovY = 0.57735f;
constexpr float aspect = 16.0f / 9.0f;
constexpr float clusterNear = 0.1f;
constexpr float clusterFar = 200.0f;

// Clusters as in clustered forward shading: 16x9 screen tiles times exponential depth slices.
// count is split into as many slices as needed.
std::vector<ClusterBox> makeClusters(u32 count) {
    constexpr u32 tilesX = 16;
    constexpr u32 tilesY = 9;
    const u32 slices = (count + tilesX * tilesY - 1) / (tilesX * tilesY);

    std::vector<ClusterBox> clusters(count);
    for(u32 i = 0; i != count; ++i) {
        const u32 x = i % tilesX;
        const u32 y = (i / tilesX) % tilesY;
        const u32 z = i / (tilesX * tilesY);
        const float d0 = clusterNear * std::pow(clusterFar / clusterNear, float(z) / float(slices));
        const float d1 = clusterNear * std::pow(clusterFar / clusterNear, float(z + 1) / float(slices));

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
std::vector<glm::vec4> makeLights(u32 count, std::mt19937& rng) {
    std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
    std::uniform_real_distribution<float> depth(0.5f, 120.0f);
    std::uniform_real_distribution<float> radius(1.0f, 8.0f);

    std::vector<glm::vec4> lights(count);
    for(glm::vec4& light : lights) {
        const float d = depth(rng);
        light = glm::vec4(unit(rng) * tanHalfFovY * aspect * d, unit(rng) * tanHalfFovY * d, -d, radius(rng));
    }
    return lights;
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
    const auto end = clock::now() + std::chrono::milliseconds(opt.budgetMs);
    while(ns.size() < opt.maxSamples && (ns.size() < opt.minSamples || clock::now() < end)) {
        if(opt.gapUs) {
            std::this_thread::sleep_for(std::chrono::microseconds(opt.gapUs));
        }
        const auto t0 = clock::now();
        call();
        const auto t1 = clock::now();
        ns.push_back(std::chrono::duration<double, std::nano>(t1 - t0).count());
    }

    std::sort(ns.begin(), ns.end());
    const auto pct = [&](double p) { return ns[size_t(p * double(ns.size() - 1))]; };
    return Stats{ u32(ns.size()), pct(0.5), pct(0.1), pct(0.9), ns.front() };
}

void printRow(const Options& opt, const char* mode, u32 count, const Stats& s) {
    std::printf("%s,%s,%u,%u,%u,%u,%u,%.0f,%.0f,%.0f,%.0f\n",
        opt.workload.c_str(), mode, count, opt.gapUs, std::thread::hardware_concurrency(), ThreadPool::instance().workerCount(),
        s.samples, s.median, s.p10, s.p90, s.min);
    std::fflush(stdout);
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

    Camera camera;
    camera.setView(glm::lookAt(glm::vec3(0.0f), glm::vec3(0.0f, 0.0f, -1.0f), glm::vec3(0.0f, 1.0f, 0.0f)));
    const Frustum frustum = camera.buildFrustum();

    std::mt19937 rng(42);

    // Same lights for every cluster count, from their own seed
    std::mt19937 lightRng(7);
    const std::vector<glm::vec4> lights = makeLights(opt.lights, lightRng);
    const u32 lightCount = u32(lights.size());

    std::printf("workload,mode,count,gap_us,hw_threads,workers,samples,median_ns,p10_ns,p90_ns,min_ns\n");
    for(const u32 count : opt.counts) {
        if(opt.workload == "lights") {
            const std::vector<ClusterBox> clusters = makeClusters(count);
            std::vector<ClusterLights> clusterLights(count);

            // Clustered shading's light assignment: every light's sphere against one cluster's box
            const auto assign = [&](u32 i) {
                const ClusterBox& box = clusters[i];
                ClusterLights& out = clusterLights[i];
                u32 n = 0;
                for(u32 l = 0; l != lightCount; ++l) {
                    const glm::vec3 pos = glm::vec3(lights[l]);
                    const float radius = lights[l].w;
                    const glm::vec3 d = pos - glm::clamp(pos, box.min, box.max);
                    if(glm::dot(d, d) <= radius * radius && n != maxLightsPerCluster) {
                        out.indices[n++] = u16(l);
                    }
                }
                out.count = n;
            };

            const Stats seq = measure(opt, [&] {
                for(u32 i = 0; i != count; ++i) {
                    assign(i);
                }
            });
            printRow(opt, "sequential", count, seq);
            printRow(opt, "pool", count, measure(opt, [&] { parallelFor(count, assign); }));

            // Also keeps the compiler from dropping the work
            u64 total = 0;
            u32 full = 0;
            for(const ClusterLights& c : clusterLights) {
                total += c.count;
                full += c.count == maxLightsPerCluster ? 1u : 0u;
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
            const Stats seq = measure(opt, [&] {
                for(u32 i = 0; i != count; ++i) {
                    cull(i);
                }
            });
            printRow(opt, "sequential", count, seq);
            printRow(opt, "pool", count, measure(opt, [&] { parallelFor(count, cull); }));

            // Also keeps the compiler from dropping the work
            u32 visibleCount = 0;
            for(const u8 v : visible) {
                visibleCount += v;
            }
            std::fprintf(stderr, "count %u: %.0f%% visible\n", count, 100.0 * visibleCount / count);
        } else {
            printRow(opt, "pool", count, measure(opt, [&] { parallelFor(count, empty); }));
        }
    }

    return 0;
}
