// GPU-side copies of the C++ structs in shaderStructs.h.
// Keep the padding: Vulkan UBOs use std140-like rules, so a float3 is followed by 4 bytes.
// Fields are `public` so other modules can read them after `import structs;`.

module structs;

public struct CameraData {
    public float4x4 viewProj;
    public float4x4 invViewProj;
    public float3 position;
    public float padding;
};

// Light clusters, same layout as in shaderStructs.h
public static const uint clusterCountX = 16;
public static const uint clusterCountY = 9;
public static const uint clusterCountZ = 24;

public struct FrameData {
    public CameraData camera;

    public float3 sunDir;
    public uint pointLightCount;

    public float3 sunColor;
    public float iblIntensity;

    public float clusterDepthScale;
    public float clusterDepthBias;
    public float padding0;
    public float padding1;
};

public struct PointLight {
    public float3 position;
    public float radius;
    public float3 color;
    public float padding;
};

// Push constants for per-draw data (model matrix, material factors, exposure, ...).
// Offsets must match nebula::PushConstants in Program.h.
public struct PushConstants {
    public float4x4 model;
    public float3 baseColorFactor;
    public float alphaCutoff;
    public float2 metalRoughFactor;
    public float2 viewportSize;
    public float3 emissiveFactor;
    public float intensity;
    public float exposure;
};

[[vk::binding(0, 0)]]
public ConstantBuffer<FrameData> frame;

[[vk::push_constant]]
public PushConstants pc;
