#pragma once
// ara-engine: top-level application orchestrator

#include "app/Camera.h"
#include "core/Base.h"
#include "core/Error.h"
#include "core/Signals.h"
#include "core/Types.h"
#include "gpu/DescriptorManager.h"
#include <chrono>
#include <string>
#include <vulkan/vulkan.h>

// Forward
class Window;
class VulkanContext;
class SlangCompiler;
class ShaderRegistry;
class Texture;
class ImageReadback;
class Buffer;
struct GLFWwindow;
namespace ara {
class BrickMap;
}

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

    // World generation (card #43). Fixed defaults make every run reproducible.
    u32 worldSeed = 1;
    i32 worldRadiusBricks = 64;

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

    // ── Camera and world (MCP state.get / camera.set) ───────────────
    [[nodiscard]] const ara::Camera &camera() const { return m_camera; }
    void setCamera(const Vec3 &position, f32 yawDegrees, f32 pitchDegrees);
    [[nodiscard]] std::size_t worldBricksAllocated() const;
    [[nodiscard]] std::size_t worldBrickCapacity() const;
    [[nodiscard]] u32 worldSeed() const { return m_config.worldSeed; }
    [[nodiscard]] i32 worldRadiusBricks() const { return m_config.worldRadiusBricks; }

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

    // ── World and camera (card #43) ────────────────────────────────
    std::unique_ptr<ara::BrickMap> m_world;
    // World buffers as the shader sees them (set 0 bindings 2..5), device local.
    std::unique_ptr<Buffer> m_worldTopGrid;
    std::unique_ptr<Buffer> m_worldPool;
    std::unique_ptr<Buffer> m_worldOccupancy;
    std::unique_ptr<Buffer> m_worldHeaders;
    // Frame constants (set 0 binding 1): a host-visible UBO, kept mapped and
    // rewritten every frame.
    std::unique_ptr<Buffer> m_frameConstants;
    FrameConstants *m_frameConstantsData = nullptr;
    ara::Camera m_camera;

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
    Result<void> initWorld();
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
    // Descriptor bindings of the current frame (image, constants, world buffers).
    [[nodiscard]] ComputeBindings computeBindings() const;
    // Uploads one CPU-side span into a device-local storage buffer.
    Result<void> uploadWorldBuffer(std::unique_ptr<Buffer> &destination, const void *data,
                                   std::size_t bytes, const char *name);
    // Recomputes and uploads the per-frame constants (camera, time, colour).
    void writeFrameConstants(const float clearColor[4]);
    void transitionLayout(VkCommandBuffer cmd, VkImage image, VkImageLayout oldLayout,
                          VkImageLayout newLayout);
};
