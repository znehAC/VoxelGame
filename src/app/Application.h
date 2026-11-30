#pragma once
// ara-engine: top-level application orchestrator

#include "core/Base.h"
#include "core/Error.h"
#include "core/Types.h"
#include <csignal>
#include <string>
#include <vulkan/vulkan.h>

// Forward
class Window;
class VulkanContext;
class DescriptorManager;
class SlangCompiler;
class ShaderRegistry;
class Texture;
class ImageReadback;
struct GLFWwindow;

namespace ara {

// Set to 1 by the SIGTERM/SIGINT handler installed in main(); the frame loop
// polls it and leaves. Plain sig_atomic_t so the handler stays async-signal-safe.
extern volatile std::sig_atomic_t g_quitRequested;

} // namespace ara

// Everything init() takes from the command line: no size, validation or mode is
// hardcoded in the application any more.
struct ApplicationConfig {
    bool headless = false;
    bool enableValidation = true;
    u32 width = 1920;
    u32 height = 1080;
    // Frame budget. 0 means "until the window closes or a quit signal lands",
    // which only a windowed run may ask for.
    u64 frames = 0;
    std::string capturePath;      // empty = no capture
    bool captureFrameSet = false; // false = capture the last frame of the run
    u64 captureFrame = 0;         // 0-based index of the frame to capture
};

class Application {
  public:
    Application();
    ~Application();

    Application(const Application &) = delete;
    Application &operator=(const Application &) = delete;

    Result<void> init(const ApplicationConfig &config);
    // Runs the frame loop until the frame budget, the window close or a quit
    // signal lands. Fails only on an unrecoverable environment error, so main()
    // can exit with a non-zero code.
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
    std::unique_ptr<ImageReadback> m_readback;

    // ── Configuration ───────────────────────────────────────────────
    ApplicationConfig m_config;

    // ── Pipeline state ──────────────────────────────────────────────
    VkPipelineLayout m_computeLayout = VK_NULL_HANDLE;
    VkPipeline m_computePipeline = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_descLayout = VK_NULL_HANDLE;
    VkDescriptorSet m_descriptorSet = VK_NULL_HANDLE;

    // ── Frame timing ────────────────────────────────────────────────
    f64 m_time = 0.0;
    u32 m_frameCount = 0;
    bool m_shutdownDone = false;
    bool m_captureDone = false;
    // Last framebuffer size seen, so a resize rebuilds the swapchain exactly once.
    u32 m_lastFramebufferWidth = 0;
    u32 m_lastFramebufferHeight = 0;

    // ── Internal ────────────────────────────────────────────────────
    Result<void> initWindow();
    Result<void> initVulkan();
    Result<void> initSlang();
    Result<void> initOutputImage();
    Result<void> initPipeline();

    Result<void> runWindowed();
    Result<void> runHeadless();

    // Compute pass into m_outputImage; leaves it in TRANSFER_SRC_OPTIMAL.
    void recordCompute(VkCommandBuffer cmd);
    // Compute pass + blit of the output image into the acquired swapchain image.
    void recordFrame(VkCommandBuffer cmd, u32 swapchainImageIndex);
    void updateFrame(f64 dt);

    // ── Helpers ─────────────────────────────────────────────────────
    // Rebuilds the storage image and the descriptor set for the current
    // swapchain extent (device must be idle or the frame not yet recorded).
    Result<void> rebuildOutputImage();
    // Reads the output image back and writes m_config.capturePath. Waits for the
    // frame that produced it, so it must run after endFrame()/endOffscreenFrame().
    Result<void> captureOutputImage();
    void transitionLayout(VkCommandBuffer cmd, VkImage image, VkImageLayout oldLayout,
                          VkImageLayout newLayout);
};
