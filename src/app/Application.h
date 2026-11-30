#pragma once
// ara-engine: top-level application orchestrator

#include "core/Base.h"
#include "core/Error.h"
#include "core/Signals.h"
#include "core/Types.h"
#include <chrono>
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

// Everything init() takes from the command line: no size, validation or mode is
// hardcoded in the application any more.
struct ApplicationConfig {
    // Windowed and headless run a fixed frame budget (or none, for the window);
    // Mcp keeps the process alive and takes frame budgets per command.
    RunMode mode = RunMode::Windowed;
    bool enableValidation = true;
    u32 width = 1920;
    u32 height = 1080;
    // Frame budget. 0 means "until the window closes or a quit signal lands",
    // which only a windowed run may ask for.
    u64 frames = 0;
    std::string capturePath;      // empty = no capture
    bool captureFrameSet = false; // false = capture the last frame of the run
    u64 captureFrame = 0;         // 0-based index of the frame to capture

    // Every non-windowed mode is windowless: no surface, no swapchain, no GLFW.
    [[nodiscard]] bool headless() const { return mode != RunMode::Windowed; }
};

class Application {
  public:
    Application();
    ~Application();

    Application(const Application &) = delete;
    Application &operator=(const Application &) = delete;

    Result<void> init(const ApplicationConfig &config);
    // Runs until the frame budget, the window close or a quit signal lands
    // (windowed/headless), or until the MCP client asks to quit or stdin closes.
    // Fails only on an unrecoverable environment error, so main() can exit with
    // a non-zero code.
    Result<void> run();
    void shutdown();

    // ── Read-only state (the MCP state.get tool, and nothing else) ──
    [[nodiscard]] u64 frameCount() const { return m_frameCount; }
    [[nodiscard]] f64 simulatedTime() const { return m_time; }
    // Seconds since init() completed: the denominator of the reported fps.
    [[nodiscard]] f64 wallTimeSeconds() const;
    [[nodiscard]] bool headlessMode() const { return m_config.headless(); }
    [[nodiscard]] bool validationEnabled() const { return m_config.enableValidation; }
    [[nodiscard]] bool captureDone() const { return m_captureDone; }
    [[nodiscard]] VkExtent2D outputExtent() const;

    // ── Frame step (headless/MCP share it; never inside a frame) ────
    // One offscreen frame: fixed simulated timestep, no acquire, no present.
    Result<void> stepOffscreenFrame();

    // Reads the output image back and writes it to `path`. Waits for the frame
    // that produced it, so it must run after endFrame()/endOffscreenFrame().
    Result<void> captureOutputImage(const std::string &path);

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
    u64 m_frameCount = 0;
    // Wall clock start (set when init() finishes) for the reported fps. A
    // long-lived MCP server would wrap a u32 frame counter in ~29 h.
    std::chrono::steady_clock::time_point m_wallStart{};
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
    Result<void> runMcp(); // implemented in Mcp.cpp

    // Compute pass into m_outputImage; leaves it in TRANSFER_SRC_OPTIMAL.
    void recordCompute(VkCommandBuffer cmd);
    // Compute pass + blit of the output image into the acquired swapchain image.
    void recordFrame(VkCommandBuffer cmd, u32 swapchainImageIndex);
    void updateFrame(f64 dt);

    // ── Helpers ─────────────────────────────────────────────────────
    // Rebuilds the storage image and the descriptor set for the current
    // swapchain extent (device must be idle or the frame not yet recorded).
    Result<void> rebuildOutputImage();
    void transitionLayout(VkCommandBuffer cmd, VkImage image, VkImageLayout oldLayout,
                          VkImageLayout newLayout);
};
