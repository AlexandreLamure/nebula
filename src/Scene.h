#ifndef SCENE_H
#define SCENE_H

#include <SceneObject.h>
#include <PointLight.h>
#include <Camera.h>
#include <TypedBuffer.h>
#include <shaderStructs.h>

#include <vector>
#include <memory>

namespace nebula {

class Scene : NonMovable {

    public:
        Scene();

        static Result<std::unique_ptr<Scene>> fromGltf(const std::string& fileName);

        void prepareFrame();
        void renderDepth() const;
        void render();

        void addObject(SceneObject obj);
        void addLight(PointLight obj);
        void clearLights();

        Span<const SceneObject> objects() const;
        Span<const PointLight> pointLights() const;

        Camera& camera();
        const Camera& camera() const;

        void setEnvmap(std::shared_ptr<Texture> env);
        void setIblIntensity(float intensity);

        void setSun(float altitude, float azimuth, glm::vec3 color = glm::vec3(1.0f));

    private:
        void prepareObjects();
        void prepareLightClusters();
        void buildClusterBoxes();

        std::vector<SceneObject> _objects;
        std::vector<PointLight> _pointLights;

        std::vector<u32> _opaqueDraws;
        std::vector<u32> _transparentDraws;

        glm::vec3 _sunDirection = glm::vec3(0.2f, 1.0f, 0.1f);
        glm::vec3 _sunColor = glm::vec3(1.0f);

        std::shared_ptr<Texture> _envmap;
        float _iblIntensity = 1.0f;
        Material _skyMaterial;
        std::shared_ptr<Program> _depthProgram;
        std::shared_ptr<Program> _depthAlphaTestProgram;

        TypedBuffer<shader::FrameData> _frameUbo;
        TypedBuffer<shader::PointLight> _lightBuffer;

        // View-space box of each light cluster, rebuilt when the projection changes
        struct ClusterBox {
            glm::vec3 min;
            glm::vec3 max;
        };
        std::vector<ClusterBox> _clusterBoxes;
        glm::mat4 _clusterBoxesProj = glm::mat4(0.0f);

        // Per-frame scratch, kept between frames to avoid reallocating
        std::vector<glm::vec4> _viewLights;       // xyz = view-space position, w = radius
        std::vector<u32> _clusterLightCounts;     // Lights found per cluster
        std::vector<u32> _clusterLightScratch;    // maxLightsPerCluster indices per cluster

        TypedBuffer<glm::uvec2> _clusterBuffer;   // Per cluster: offset and count in _clusterLightBuffer
        TypedBuffer<u32> _clusterLightBuffer;     // Light indices of all clusters, packed

        Camera _camera;
};

}

#endif // SCENE_H
