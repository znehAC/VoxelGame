// ara-engine Phase 1: simple clear-screen compute shader
// Validates the Slang → SPIR-V → Vulkan compute pipeline

struct PushConstants
{
    float4 clearColor;
};

// Push constants (mapped to VkPushConstantRange)
[[vk::push_constant]] ConstantBuffer<PushConstants> g_push;

// Output storage image (binding 0, set 0)
[[vk::binding(0, 0)]] RWTexture2D<float4> g_output;

[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint width, height;
    g_output.GetDimensions(width, height);

    if (tid.x >= width || tid.y >= height)
        return;

    g_output[tid.xy] = g_push.clearColor;
}
