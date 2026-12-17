// Loads the meshes of a glTF file the way SceneLoader does: one mesh per
// (node, triangle primitive), positions only. Used by bench_threadpool.

#ifndef GLTF_MESHES_H
#define GLTF_MESHES_H

#include <glm/glm.hpp>
#include <utils.h>

#include <string>
#include <vector>

namespace nebula {

// Vertex positions of every mesh, in node order; empty on failure
std::vector<std::vector<glm::vec3>> loadGltfMeshes(const std::string& path);

}

#endif // GLTF_MESHES_H
