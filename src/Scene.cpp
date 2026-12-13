#include "Scene.h"

#include "VkContext.h"
#include "ThreadPool.h"
#include "TimestampQuery.h"

#include <algorithm>
#include <cmath>

namespace nebula {

// Clusters slice view depth exponentially from clusterNear to clusterFar.
// Closer pixels use the first slice, farther ones the last.
static constexpr float clusterNear = 0.1f;
static constexpr float clusterFar = 1000.0f;

// Lights one cluster can hold; any more are dropped
static constexpr u32 maxLightsPerCluster = 256;

// View depth where slice z starts. Slice 0 starts at the eye.
static float clusterSliceStart(u32 z) {
    if(z == 0) {
        return 0.0f;
    }
    return clusterNear * std::pow(clusterFar / clusterNear, float(z) / float(shader::clusterCountZ));
}

Scene::Scene() {
    _skyMaterial.setProgram(Program::fromFiles("screen.slang", "sky.slang"));
    _skyMaterial.setDepthTestMode(DepthTestMode::None);

    _depthProgram = Program::fromFiles("basic.slang", "depth.slang");
    _depthAlphaTestProgram = Program::fromFiles("basic.slang", "depth_ALPHA_TEST.slang");

    _envmap = std::make_shared<Texture>(Texture::emptyCubemap(4, ImageFormat::RGBA8_UNORM));
}

void Scene::addObject(SceneObject obj) {
    _objects.emplace_back(std::move(obj));
}

void Scene::addLight(PointLight obj) {
    _pointLights.emplace_back(std::move(obj));
}

void Scene::clearLights() {
    _pointLights.clear();
}

Span<const SceneObject> Scene::objects() const {
    return _objects;
}

Span<const PointLight> Scene::pointLights() const {
    return _pointLights;
}

Camera& Scene::camera() {
    return _camera;
}

const Camera& Scene::camera() const {
    return _camera;
}

void Scene::setEnvmap(std::shared_ptr<Texture> env) {
    _envmap = std::move(env);
}

void Scene::setIblIntensity(float intensity) {
    _iblIntensity = intensity;
}

void Scene::setSun(float altitude, float azimuth, glm::vec3 color) {
    // Convert from degrees to radians
    const float alt = glm::radians(altitude);
    const float azi = glm::radians(azimuth);
    // Convert from polar to cartesian
    _sunDirection = glm::vec3(sin(azi) * cos(alt), sin(alt), cos(azi) * cos(alt));
    _sunColor = color;
}

void Scene::buildClusterBoxes() {
    const glm::mat4& proj = _camera.projectionMatrix();
    // View-space x/y per unit of depth at NDC 1
    const float slopeX = 1.0f / proj[0][0];
    const float slopeY = 1.0f / proj[1][1];

    _clusterBoxes.resize(shader::clusterCount);
    for(u32 z = 0; z != shader::clusterCountZ; ++z) {
        const float d0 = clusterSliceStart(z);
        const float d1 = clusterSliceStart(z + 1);
        for(u32 y = 0; y != shader::clusterCountY; ++y) {
            const float y0 = (2.0f * float(y) / float(shader::clusterCountY) - 1.0f) * slopeY;
            const float y1 = (2.0f * float(y + 1) / float(shader::clusterCountY) - 1.0f) * slopeY;
            for(u32 x = 0; x != shader::clusterCountX; ++x) {
                const float x0 = (2.0f * float(x) / float(shader::clusterCountX) - 1.0f) * slopeX;
                const float x1 = (2.0f * float(x + 1) / float(shader::clusterCountX) - 1.0f) * slopeX;

                // The tile's sides go through the eye: the box spans its corners at both depths.
                // View space looks down -Z.
                const float xs[] = { x0 * d0, x0 * d1, x1 * d0, x1 * d1 };
                const float ys[] = { y0 * d0, y0 * d1, y1 * d0, y1 * d1 };
                const u32 index = x + shader::clusterCountX * (y + shader::clusterCountY * z);
                _clusterBoxes[index] = ClusterBox{
                    glm::vec3(*std::min_element(std::begin(xs), std::end(xs)), *std::min_element(std::begin(ys), std::end(ys)), -d1),
                    glm::vec3(*std::max_element(std::begin(xs), std::end(xs)), *std::max_element(std::begin(ys), std::end(ys)), -d0),
                };
            }
        }
    }
    _clusterBoxesProj = proj;
}

void Scene::prepareLightClusters() {
    PROFILE_GPU("Light clusters");
    DEBUG_ASSERT(!_camera.isOrthographic());
    if(_camera.projectionMatrix() != _clusterBoxesProj) {
        buildClusterBoxes();
    }

    // Move the lights to view space, where the cluster boxes are
    const glm::mat4& view = _camera.viewMatrix();
    const u32 lightCount = u32(_pointLights.size());
    _viewLights.resize(lightCount);
    for(u32 i = 0; i != lightCount; ++i) {
        const PointLight& light = _pointLights[i];
        _viewLights[i] = glm::vec4(glm::vec3(view * glm::vec4(light.position(), 1.0f)), light.radius());
    }

    _clusterLightCounts.resize(shader::clusterCount);
    _clusterLightScratch.resize(shader::clusterCount * maxLightsPerCluster);

    // Each cluster tests every light's sphere against its box and writes only its own slot
    parallelFor(shader::clusterCount, [&](u32 c) {
        const ClusterBox& box = _clusterBoxes[c];
        u32* indices = &_clusterLightScratch[c * maxLightsPerCluster];
        u32 count = 0;
        for(u32 i = 0; i != lightCount; ++i) {
            const glm::vec3 pos = glm::vec3(_viewLights[i]);
            const float radius = _viewLights[i].w;
            // Squared distance from the light to the closest point of the box
            const glm::vec3 d = pos - glm::clamp(pos, box.min, box.max);
            if(glm::dot(d, d) <= radius * radius && count != maxLightsPerCluster) {
                indices[count++] = i;
            }
        }
        _clusterLightCounts[c] = count;
    });

    // Pack the per-cluster lists into one buffer for the GPU
    u32 total = 0;
    for(const u32 count : _clusterLightCounts) {
        total += count;
    }

    _clusterBuffer = TypedBuffer<glm::uvec2>(nullptr, shader::clusterCount);
    _clusterLightBuffer = TypedBuffer<u32>(nullptr, std::max(total, 1u));
    {
        auto ranges = _clusterBuffer.map(AccessType::WriteOnly);
        auto indices = _clusterLightBuffer.map(AccessType::WriteOnly);
        u32 offset = 0;
        for(u32 c = 0; c != shader::clusterCount; ++c) {
            const u32 count = _clusterLightCounts[c];
            ranges[c] = glm::uvec2(offset, count);
            std::copy_n(&_clusterLightScratch[c * maxLightsPerCluster], count, indices.data() + offset);
            offset += count;
        }
    }
}

void Scene::prepareObjects() {
    const u32 count = u32(_objects.size());
    const Frustum frustum = _camera.buildFrustum();

    std::vector<Sphere> boundsWs(count);
    std::vector<u8> visible(count);

    parallelFor(count, [&](u32 i) {
        boundsWs[i] = _objects[i].computeBoundingSphereWs();
        visible[i] = frustumSphereIntersection(frustum, boundsWs[i]) ? 1u : 0u;
    });

    _opaqueDraws.clear();
    _transparentDraws.clear();
    _opaqueDraws.reserve(count);
    _transparentDraws.reserve(count);

    for(u32 i = 0; i != count; ++i) {
        if(!visible[i]) {
            continue;
        }
        if(_objects[i].material().isOpaque()) {
            _opaqueDraws.push_back(i);
        } else {
            _transparentDraws.push_back(i);
        }
    }

    // Group by pipeline, then material (descriptors), then mesh (VBO/IBO).
    std::sort(_opaqueDraws.begin(), _opaqueDraws.end(), [this](u32 a, u32 b) {
        const SceneObject& oa = _objects[a];
        const SceneObject& ob = _objects[b];
        const Program* pa = &oa.material().program();
        const Program* pb = &ob.material().program();
        if(pa != pb) {
            return pa < pb;
        }
        const Material* ma = &oa.material();
        const Material* mb = &ob.material();
        if(ma != mb) {
            return ma < mb;
        }
        return &oa.mesh() < &ob.mesh();
    });

    // Back-to-front so alpha blending composites correctly.
    const glm::vec3 camPos = _camera.position();
    std::sort(_transparentDraws.begin(), _transparentDraws.end(), [&](u32 a, u32 b) {
        const glm::vec3 da = boundsWs[a]._center - camPos;
        const glm::vec3 db = boundsWs[b]._center - camPos;
        const float distA = glm::dot(da, da);
        const float distB = glm::dot(db, db);
        if(distA != distB) {
            return distA > distB;
        }
        return a < b;
    });
}

void Scene::prepareFrame() {
    // Recreated each frame; ~ByteBuffer defers GPU free until this frame's fence
    _frameUbo = TypedBuffer<shader::FrameData>(nullptr, 1);
    {
        auto mapping = _frameUbo.map(AccessType::WriteOnly);
        mapping[0].camera.viewProj = _camera.viewProjMatrix();
        mapping[0].camera.invViewProj = glm::inverse(_camera.viewProjMatrix());
        mapping[0].camera.position = _camera.position();
        mapping[0].pointLightCount = u32(_pointLights.size());
        mapping[0].sunColor = _sunColor;
        mapping[0].sunDir = glm::normalize(_sunDirection);
        mapping[0].iblIntensity = _iblIntensity;
        // Inverse of clusterSliceStart(): slice = log(depth / clusterNear) * clusterCountZ / log(clusterFar / clusterNear)
        const float depthScale = float(shader::clusterCountZ) / std::log(clusterFar / clusterNear);
        mapping[0].clusterDepthScale = depthScale;
        mapping[0].clusterDepthBias = -std::log(clusterNear) * depthScale;
    }

    _lightBuffer = TypedBuffer<shader::PointLight>(nullptr, std::max(_pointLights.size(), size_t(1)));
    {
        auto mapping = _lightBuffer.map(AccessType::WriteOnly);
        for(size_t i = 0; i != _pointLights.size(); ++i) {
            const auto& light = _pointLights[i];
            mapping[i] = {
                light.position(),
                light.radius(),
                light.color(),
                0.0f
            };
        }
    }

    prepareLightClusters();

    DEBUG_ASSERT(_envmap && !_envmap->isNull());
    bindFrame({
        .ubo = _frameUbo.vkBuffer(),
        .uboSize = _frameUbo.byteSize(),
        .lights = _lightBuffer.vkBuffer(),
        .lightsSize = _lightBuffer.byteSize(),
        .clusters = _clusterBuffer.vkBuffer(),
        .clustersSize = _clusterBuffer.byteSize(),
        .clusterLights = _clusterLightBuffer.vkBuffer(),
        .clusterLightsSize = _clusterLightBuffer.byteSize(),
        .env = _envmap.get(),
        .brdf = &brdfLut(),
    });

    prepareObjects();
}

void Scene::renderDepth() const {
    DEBUG_ASSERT(_frameUbo.vkBuffer() && _depthProgram && _depthAlphaTestProgram);

    for(const u32 i : _opaqueDraws) {
        const SceneObject& obj = _objects[i];

        RasterState raster = obj.material().rasterState();
        raster.alphaBlend = false;
        raster.depthTestEnable = true;
        raster.depthWriteEnable = true;
        raster.depthCompareOp = VK_COMPARE_OP_GREATER_OR_EQUAL;

        // Override the shader to only write depth
        const Program& program = obj.material().isAlphaTested()
            ? *_depthAlphaTestProgram
            : *_depthProgram;
        obj.render(program, raster);
    }
}

void Scene::render() {
    DEBUG_ASSERT(_frameUbo.vkBuffer());

    for(const u32 i : _opaqueDraws) {
        const SceneObject& obj = _objects[i];
        // Override the depth state. Depth is already written by the z-prepass.
        RasterState raster = obj.material().rasterState();
        raster.depthTestEnable = true;
        raster.depthWriteEnable = false;
        raster.depthCompareOp = VK_COMPARE_OP_EQUAL;
        obj.render(obj.material().program(), raster);
    }

    // Draw sky
    {
        PushConstants push = _skyMaterial.buildPushConstants();
        push.set(HASH("intensity"), _iblIntensity);
        // After the z-prepass, leftover pixels still have the reverse-Z far value (0).
        // The fullscreen sky triangle sits at z=0, so Equal shades only uncovered pixels.
        RasterState raster = _skyMaterial.rasterState();
        raster.cullMode = VK_CULL_MODE_NONE;
        raster.depthTestEnable = true;
        raster.depthWriteEnable = false;
        raster.depthCompareOp = VK_COMPARE_OP_EQUAL;
        drawFullscreen(_skyMaterial.program(), raster, _skyMaterial.passResources(), push);
    }

    for(const u32 i : _transparentDraws) {
        _objects[i].render();
    }

    // Release this frame's UBOs so ~ByteBuffer queues them on this frame's fence.
    _frameUbo = {};
    _lightBuffer = {};
    _clusterBuffer = {};
    _clusterLightBuffer = {};
}

}
