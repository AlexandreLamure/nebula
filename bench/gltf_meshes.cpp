#include "gltf_meshes.h"

// Geometry only: no image decoding
#define TINYGLTF_IMPLEMENTATION
#define TINYGLTF_NO_STB_IMAGE
#define TINYGLTF_NO_STB_IMAGE_WRITE
#define TINYGLTF_NO_EXTERNAL_IMAGE
#define TINYGLTF_NOEXCEPTION
#include <tinygltf/tiny_gltf.h>

#include <cstdio>
#include <cstring>
#include <set>

namespace nebula {

namespace {

// Nodes reachable from the scene, like SceneLoader's parseNodeTransforms()
void collectNodes(const tinygltf::Model& gltf, int node, std::set<int>& nodes) {
    if(!nodes.insert(node).second) {
        return;
    }
    for(const int child : gltf.nodes[node].children) {
        collectNodes(gltf, child, nodes);
    }
}

// Copies the POSITION accessor into vertices[].position
bool readPositions(const tinygltf::Model& gltf, const tinygltf::Accessor& accessor, std::vector<Vertex>& vertices) {
    if(accessor.componentType != TINYGLTF_COMPONENT_TYPE_FLOAT || accessor.type != TINYGLTF_TYPE_VEC3
        || accessor.sparse.isSparse || accessor.bufferView < 0) {
        return false;
    }
    const tinygltf::BufferView& view = gltf.bufferViews[accessor.bufferView];
    const size_t stride = view.byteStride ? view.byteStride : 3 * sizeof(float);
    const unsigned char* data = gltf.buffers[view.buffer].data.data() + view.byteOffset + accessor.byteOffset;
    vertices.resize(accessor.count);
    for(size_t i = 0; i != accessor.count; ++i) {
        std::memcpy(&vertices[i].position, data + i * stride, 3 * sizeof(float));
    }
    return true;
}

}

std::vector<std::vector<Vertex>> loadGltfMeshes(const std::string& path) {
    tinygltf::Model gltf;
    tinygltf::TinyGLTF loader;
    // Images embedded in a .glb still reach this callback: skip them
    loader.SetImageLoader([](tinygltf::Image*, const int, std::string*, std::string*, int, int, const unsigned char*, int, void*) {
        return true;
    }, nullptr);
    std::string error;
    std::string warning;
    const bool binary = path.size() >= 4 && path.compare(path.size() - 4, 4, ".glb") == 0;
    const bool ok = binary ? loader.LoadBinaryFromFile(&gltf, &error, &warning, path)
                           : loader.LoadASCIIFromFile(&gltf, &error, &warning, path);
    if(!ok) {
        std::fprintf(stderr, "Cannot load %s: %s\n", path.c_str(), error.c_str());
        return {};
    }

    std::set<int> nodes; // Sorted: SceneLoader visits them in hash-map order instead
    if(gltf.defaultScene >= 0) {
        for(const int node : gltf.scenes[gltf.defaultScene].nodes) {
            collectNodes(gltf, node, nodes);
        }
    } else {
        for(int i = 0; i != int(gltf.nodes.size()); ++i) {
            nodes.insert(i);
        }
    }

    std::vector<std::vector<Vertex>> meshes;
    u32 skipped = 0;
    for(const int node : nodes) {
        const int mesh = gltf.nodes[node].mesh;
        if(mesh < 0) {
            continue;
        }
        // A mesh used by several nodes is built once per node, as in SceneLoader
        for(const tinygltf::Primitive& prim : gltf.meshes[mesh].primitives) {
            const auto position = prim.attributes.find("POSITION");
            if(prim.mode != TINYGLTF_MODE_TRIANGLES || position == prim.attributes.end()) {
                continue;
            }
            std::vector<Vertex> vertices;
            if(!readPositions(gltf, gltf.accessors[position->second], vertices) || vertices.empty()) {
                ++skipped;
                continue;
            }
            meshes.push_back(std::move(vertices));
        }
    }
    if(skipped) {
        std::fprintf(stderr, "Skipped %u primitives with unsupported positions\n", skipped);
    }
    return meshes;
}

}
