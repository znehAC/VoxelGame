#pragma once
// ara-engine: top-level application orchestrator

#include "core/Base.h"
#include "core/Error.h"
#include "core/Types.h"
#include <vulkan/vulkan.h>

// Forward
class Window;
class VulkanContext;
class DescriptorManager;
class SlangCompiler;
class ShaderRegistry;
class Texture;
struct GLFWwindow;

class Application {
public:
    Application();
    ~Application();

    Application(const Application&) = delete;
    Application& operator=(const Application&) = delete;

    Result<void> init();
    void run();
    void shutdown();

private:
    // ── Subsystems (owned) ──────────────────────────────────────────
    std::unique_ptr<Window>             m_window;
    std::unique_ptr<VulkanContext>      m_vulkan;
    std::unique_ptr<DescriptorManager>  m_descriptors;
    std::unique_ptr<SlangCompiler>      m_slang;
    std::unique_ptr<ShaderRegistry>     m_registry;
    std::unique_ptr<Texture>            m_outputImage;

    // ── Pipeline state ──────────────────────────────────────────────
    VkPipelineLayout m_computeLayout  = VK_NULL_HANDLE;
    VkPipeline       m_computePipeline = VK_NULL_HANDLE;
    VkDescriptorSet  m_descriptorSet   = VK_NULL_HANDLE;

    // ── Frame timing ────────────────────────────────────────────────
    f64 m_time = 0.0;
    u32 m_frameCount = 0;

    // ── Internal ────────────────────────────────────────────────────
    Result<void> initWindow();
    Result<void> initVulkan();
    Result<void> initSlang();
    Result<void> initOutputImage();
    Result<void> initPipeline();

    void recordFrame(VkCommandBuffer cmd, u32 swapchainImageIndex);
    void updateFrame(f64 dt);

    // ── Helpers ─────────────────────────────────────────────────────
    void transitionLayout(
        VkCommandBuffer cmd,
        VkImage image,
        VkImageLayout oldLayout,
        VkImageLayout newLayout);
};
