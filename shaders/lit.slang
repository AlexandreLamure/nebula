import structs;
import utils;
import lighting;

// Set 0 = frame (persistent). Set 1 = pass (material textures).
[[vk::binding(1, 0)]] StructuredBuffer<PointLight> pointLights;
[[vk::binding(2, 0)]] SamplerCube inEnvmap;
[[vk::binding(3, 0)]] Sampler2D brdfLut;
[[vk::binding(4, 0)]] StructuredBuffer<uint2> clusters;     // Per cluster: offset and count in clusterLights
[[vk::binding(5, 0)]] StructuredBuffer<uint> clusterLights; // Light indices of all clusters, packed
[[vk::binding(0, 1)]] Sampler2D inTexture;
[[vk::binding(1, 1)]] Sampler2D inNormalTexture;
[[vk::binding(2, 1)]] Sampler2D inMetalRough;
[[vk::binding(3, 1)]] Sampler2D inEmissive;

struct FSInput {
    [[vk::location(0)]] float3 normal : NORMAL;
    [[vk::location(1)]] float2 uv : UV;
    [[vk::location(2)]] float3 color : COLOR;
    [[vk::location(3)]] float3 position : WORLD_POS;
    [[vk::location(4)]] float3 tangent : TANGENT;
    [[vk::location(5)]] float3 bitangent : BITANGENT;
};

[shader("fragment")]
float4 fragmentMain(FSInput input) : SV_Target {
    const float3 normalMap = unpackNormalMap(inNormalTexture.Sample(input.uv).xy);
    const float3 normal = normalize(normalMap.x * input.tangent +
                                    normalMap.y * input.bitangent +
                                    normalMap.z * input.normal);

    const float4 albedoTex = inTexture.Sample(input.uv);
    const float3 baseColor = input.color.rgb * albedoTex.rgb * pc.baseColorFactor;
    const float alpha = albedoTex.a;

#ifdef ALPHA_TEST
    if(alpha <= pc.alphaCutoff) {
        discard;
    }
#endif

    const float4 metalRoughTex = inMetalRough.Sample(input.uv);
    const float roughness = max(metalRoughTex.g * pc.metalRoughFactor.y, 0.045); // clamp to avoid division by 0 and specular aliasing (cf Filament)
    const float metallic = metalRoughTex.b * pc.metalRoughFactor.x;

    const float3 toView = (frame.camera.position - input.position);
    const float3 viewDir = normalize(toView);

    float3 acc = inEmissive.Sample(input.uv).rgb * pc.emissiveFactor;
    acc += evalIbl(inEnvmap, brdfLut, normal, viewDir, baseColor, metallic, roughness) * frame.iblIntensity;
    {
        acc += frame.sunColor * evalBrdf(normal, viewDir, frame.sunDir, baseColor, metallic, roughness);

        // Find this pixel's light cluster: screen tile from NDC, depth slice from view depth (clip.w)
        const float4 clip = mul(frame.camera.viewProj, float4(input.position, 1.0));
        const float2 ndc = clip.xy / clip.w;
        const uint2 tile = uint2(clamp((ndc * 0.5 + 0.5) * float2(clusterCountX, clusterCountY), 0.0, float2(clusterCountX - 1, clusterCountY - 1)));
        const uint slice = uint(clamp(log(clip.w) * frame.clusterDepthScale + frame.clusterDepthBias, 0.0, float(clusterCountZ - 1)));
        const uint2 range = clusters[tile.x + clusterCountX * (tile.y + clusterCountY * slice)];

        for(uint k = 0; k != range.y; ++k) {
            PointLight light = pointLights[clusterLights[range.x + k]];
            const float3 toLight = (light.position - input.position);
            const float dist = length(toLight);
            const float3 lightVec = toLight / dist;

            const float att = attenuation(dist, light.radius);
            if(att <= 0.0) {
                continue;
            }

            acc += evalBrdf(normal, viewDir, lightVec, baseColor, metallic, roughness) * att * light.color;
        }
    }

    float4 outColor = float4(acc, alpha);

#ifdef DEBUG_NORMAL
    outColor = float4(normal * 0.5 + 0.5, 1.0);
#endif

#ifdef DEBUG_METAL
    outColor = float4(metallic, metallic, metallic, 1.0);
#endif

#ifdef DEBUG_ROUGH
    outColor = float4(roughness, roughness, roughness, 1.0);
#endif

#ifdef DEBUG_ENV
    outColor = float4(inEnvmap.Sample(normal).rgb, 1.0);
#endif

    return outColor;
}
