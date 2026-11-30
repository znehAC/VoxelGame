#pragma once
// ara-engine: top-level application orchestrator

#include "core/Base.h"
#include "core/Error.h"
#include "core/Signals.h"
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

    Application(const Application &) = delete;
    Application &operator=(const Application &) = delete;

    Result<void> init();
    // Runs the frame loop until the window closes or a quit signal lands.
    // Fails only on an unrecoverable environment error (the swapchain could not
    // be rebuilt), so the caller can exit with a non-zero code.
    Result<void> run();
    void shutdown();

  private:
    // ── Subsystems (owned) ──────────────────────────────────────────
    std::unique_ptr<Window> m_window;
    std::unique_ptr<VulkanContext> m_vulkan;
    std::unique_ptr<DescriptorManager> m_descriptors;
    std::unique_ptr<SlangCompiler> m_slang;
    std::unique_ptr<ShaderRegistry> m_registry;
    std::unique_ptr<Texture> m_outputImage;

    // ── Pipeline state ──────────────────────────────────────────────
    VkPipelineLayout m_computeLayout = VK_NULL_HANDLE;
    VkPipeline m_computePipeline = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_descLayout = VK_NULL_HANDLE;
    VkDescriptorSet m_descriptorSet = VK_NULL_HANDLE;

    // ── Frame timing ────────────────────────────────────────────────
    f64 m_time = 0.0;
    u32 m_frameCount = 0;
    bool m_shutdownDone = false;
    // Last framebuffer size seen, so a resize rebuilds the swapchain exactly once.
    u32 m_lastFramebufferWidth = 0;
    u32 m_lastFramebufferHeight = 0;

    // ── Internal ────────────────────────────────────────────────────
    Result<void> initWindow();
    Result<void> initVulkan();
    Result<void> initSlang();
    Result<void> initOutputImage();
    Result<void> initPipeline();

    void recordFrame(VkCommandBuffer cmd, u32 swapchainImageIndex);
    void updateFrame(f64 dt);

    // ── Helpers ─────────────────────────────────────────────────────
    // Rebuilds the storage image and the descriptor set for the current
    // swapchain extent (device must be idle or the frame not yet recorded).
    Result<void> rebuildOutputImage();
    void transitionLayout(VkCommandBuffer cmd, VkImage image, VkImageLayout oldLayout,
                          VkImageLayout newLayout);
};
