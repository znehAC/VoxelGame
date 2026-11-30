// ara-engine #44: shade pass — G-buffer to the output image
//
// Reads what `visibility.slang` wrote: euclidean distance, linear depth, packed
// normal (A2B10G10R10) and material id (R16_UINT). A miss paints a procedural
// sky from the pixel's view direction; a hit reconstructs the world position as
// `cameraPos + direction * distance`, shades one directional light with Lambert
// diffuse plus a GGX specular lobe and tone-maps with Reinhard.
//
// The output is LINEAR (RGBA16F): the PNG writer applies the sRGB transfer, so
// applying it here as well would double-encode the image.

struct FrameConstants
{
    float4x4 view;
    float4x4 proj;
    float4x4 invViewProj;
    float4 cameraPos;
    float4 clearColor;
    int4 worldMinBrick;
    int4 worldMaxBrick;
};

[[vk::binding(0, 0)]] RWTexture2D<float4> g_output;
[[vk::binding(1, 0)]] ConstantBuffer<FrameConstants> g_frame;
[[vk::binding(6, 0)]] RWTexture2D<float> g_depth;
[[vk::binding(7, 0)]] RWTexture2D<float> g_distance;
[[vk::image_format("rgb10a2")]] [[vk::binding(8, 0)]] RWTexture2D<float4> g_normal;
[[vk::image_format("r16ui")]] [[vk::binding(9, 0)]] RWTexture2D<uint> g_material;

static const float3 kLightDirection = normalize(float3(0.35, 0.85, 0.40)); // towards the light
static const float3 kLightColor = float3(1.0, 0.97, 0.92);
static const float3 kSkyTop = float3(0.12, 0.20, 0.36);
static const float3 kSkyHorizon = float3(0.62, 0.76, 0.94);

float3 albedoFor(uint material)
{
    if (material == 1u)
        return float3(0.42, 0.42, 0.44); // stone
    if (material == 2u)
        return float3(0.36, 0.24, 0.15); // dirt
    if (material == 3u)
        return float3(0.20, 0.42, 0.16); // grass
    return float3(0.50, 0.50, 0.50);     // unknown material: neutral grey
}

// GGX / Trowbridge-Reitz specular with Smith-Schlick visibility and Schlick
// Fresnel; a single directional light, no IBL.
float specularGGX(float3 normal, float3 viewDir, float3 lightDir, float roughness)
{
    const float3 halfway = normalize(viewDir + lightDir);
    const float nDotH = saturate(dot(normal, halfway));
    const float nDotL = saturate(dot(normal, lightDir));
    const float nDotV = saturate(dot(normal, viewDir));
    if (nDotL <= 0.0 || nDotV <= 0.0)
        return 0.0;

    const float a = roughness * roughness;
    const float a2 = a * a;
    const float denom = nDotH * nDotH * (a2 - 1.0) + 1.0;
    const float distribution = a2 / (3.14159265 * denom * denom);
    const float k = (roughness + 1.0) * (roughness + 1.0) / 8.0;
    const float visibility = 1.0 / ((nDotV * (1.0 - k) + k) * (nDotL * (1.0 - k) + k));
    const float fresnel = 0.04 + 0.96 * pow(1.0 - saturate(dot(halfway, viewDir)), 5.0);
    return distribution * visibility * fresnel * nDotL;
}

float3 reinhard(float3 color) { return color / (1.0 + color); }

[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint width, height;
    g_output.GetDimensions(width, height);
    if (tid.x >= width || tid.y >= height)
        return;

    const float2 uv = (float2(tid.xy) + 0.5) / float2(width, height);
    const float2 ndc = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    const float4 nearH = mul(g_frame.invViewProj, float4(ndc, 0.0, 1.0));
    const float4 farH = mul(g_frame.invViewProj, float4(ndc, 1.0, 1.0));
    const float3 direction = normalize(farH.xyz / farH.w - nearH.xyz / nearH.w);

    const float distance = g_distance[tid.xy];

    float3 color;
    if (distance < 0.0)
    {
        // Miss: procedural sky from the view direction.
        const float horizon = saturate(0.5 + 0.5 * direction.y);
        color = lerp(kSkyHorizon, kSkyTop, horizon);
    }
    else
    {
        const float3 normal = g_normal[tid.xy].xyz * 2.0 - 1.0;
        const uint material = g_material[tid.xy];
        const float3 position = g_frame.cameraPos.xyz + direction * distance;
        const float3 viewDir = -direction;

        const float nDotL = saturate(dot(normal, kLightDirection));
        const float3 albedo = albedoFor(material);
        const float3 diffuse = albedo * nDotL * kLightColor;
        const float specular = specularGGX(normal, viewDir, kLightDirection, 0.55);
        // A faint hemispheric ambient so shadowed faces are not pure black.
        const float3 ambient = albedo * 0.08 * (0.5 + 0.5 * normal.y);
        // Cheap distance haze towards the horizon colour.
        const float haze = saturate((distance - 20.0) / 80.0);
        color = lerp(diffuse + specular * kLightColor + ambient, kSkyHorizon, haze * haze);
        (void)position; // position is kept for the next pass (shadows/GI)
    }

    g_output[tid.xy] = float4(reinhard(color), 1.0);
}
