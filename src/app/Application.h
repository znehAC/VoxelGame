#pragma once
// ara-engine: top-level application orchestrator

#include "app/Camera.h"
#include "core/Base.h"
#include "core/Error.h"
#include "core/Signals.h"
#include "core/Types.h"
#include "gpu/DescriptorManager.h"
#include "world/Raycast.h"
#include <array>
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

// One texel of the G-buffer, as the MCP `gbuffer.sample` tool reports it.
struct GBufferSample {
    bool hit = false;
    f32 distance = 0.0f; // euclidean, metres
    f32 depth = 0.0f;    // linear view depth along the camera forward, metres
    u16 material = 0;
    u8 face = 0; // 0 = +X, 1 = -X, 2 = +Y, 3 = -Y, 4 = +Z, 5 = -Z
    Vec3 normal{0.0f};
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

    // Frames in flight: one UBO and one descriptor set per slot. Must match
    // VulkanContext::kMaxFramesInFlight (static_assert in Application.cpp).
    static constexpr u32 kFrameSlots = 2;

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
    [[nodiscard]] std::size_t worldCapacityPages() const;
    [[nodiscard]] std::size_t worldPagesResident() const;
    // Content hash of the resident pages (world_hash in state.get).
    [[nodiscard]] u64 worldHash() const;
    [[nodiscard]] u32 worldSeed() const { return m_config.worldSeed; }
    // Effective radius actually generated (already clamped to kMaxTerrainRadiusBricks).
    [[nodiscard]] i32 worldRadiusBricks() const { return m_config.worldRadiusBricks; }
    [[nodiscard]] const ara::TerrainBounds &worldBounds() const { return m_worldBounds; }

    // ── Ray queries (MCP raycast / gbuffer.sample) ─────────────────
    // CPU oracle over the resident world (metres in, metres out).
    [[nodiscard]] ara::RaycastHit raycast(const Vec3 &origin, const Vec3 &direction,
                                          f32 maxDistance) const;
    // Extent of the G-buffer `gbuffer.sample` reads (same as the output image);
    // lets the MCP layer reject out-of-range pixels before narrowing them.
    [[nodiscard]] VkExtent2D gbufferExtent() const;
    // Reads one texel of the last frame's G-buffer. Waits for the frame.
    [[nodiscard]] Result<GBufferSample> sampleGbuffer(u32 x, u32 y);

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
    std::unique_ptr<ImageReadback> m_readback;

    // ── Frame targets (card #54): one output image and one set of G-buffers
    // per frame in flight, indexed by the frame's slot, so a frame never writes
    // an image that another in-flight frame may still be reading.
    struct SlotImages {
        std::unique_ptr<Texture> output;
        std::unique_ptr<Texture> gDepth;    // R32F, linear view depth (m)
        std::unique_ptr<Texture> gDistance; // R32F, euclidean distance (m)
        std::unique_ptr<Texture> gNormal;   // A2B10G10R10_UNORM, normal + face axis
        std::unique_ptr<Texture> gMaterial; // R16_UINT, voxel id
    };
    std::array<SlotImages, kFrameSlots> m_slotImages;

    // ── World and camera (card #43) ────────────────────────────────
    std::unique_ptr<ara::BrickMap> m_world;
    ara::TerrainBounds m_worldBounds;
    // World buffers as the shader sees them (set 0 bindings 2..5), device local.
    std::unique_ptr<Buffer> m_worldTopGrid;
    std::unique_ptr<Buffer> m_worldPool;
    std::unique_ptr<Buffer> m_worldOccupancy;
    std::unique_ptr<Buffer> m_worldHeaders;
    // Frame constants (set 0 binding 1): one host-visible UBO per frame in
    // flight, kept mapped. A slot is only rewritten after its fence was waited
    // on, so a UBO never changes while the GPU is still reading it.
    std::array<std::unique_ptr<Buffer>, kFrameSlots> m_frameConstants;
    std::array<FrameConstants *, kFrameSlots> m_frameConstantsData{};
    ara::Camera m_camera;

    // ── Configuration ───────────────────────────────────────────────
    ApplicationConfig m_config;

    // ── Pipeline state ──────────────────────────────────────────────
    VkPipelineLayout m_computeLayout = VK_NULL_HANDLE;
    VkPipeline m_visibilityPipeline = VK_NULL_HANDLE;
    VkPipeline m_shadePipeline = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_descLayout = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, kFrameSlots> m_descriptorSets{};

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
    Result<void> initGbuffers();
    Result<void> createGbufferTextures();
    Result<void> initWorld();
    Result<void> initPipeline();

    Result<void> runWindowed();
    Result<void> runHeadless();
    Result<void> runMcp(); // implemented in Mcp.cpp

    // Two compute passes (visibility -> shade) into the slot's output image;
    // leaves that output and its four G-buffers in TRANSFER_SRC_OPTIMAL for
    // readback.
    void recordCompute(VkCommandBuffer cmd, u32 slot);
    // Compute passes + blit of the output image into the acquired swapchain image.
    void recordFrame(VkCommandBuffer cmd, u32 swapchainImageIndex);
    void updateFrame(f64 dt);

    // ── Helpers ─────────────────────────────────────────────────────
    // Rebuilds the output image, the G-buffers and the per-slot descriptor sets
    // for the current swapchain extent (device is idle when this is called).
    Result<void> rebuildOutputImage();
    // Descriptor bindings of a frame slot (images, constants, world buffers).
    [[nodiscard]] ComputeBindings computeBindings(u32 slot) const;
    // Uploads one CPU-side span into a device-local storage buffer.
    Result<void> uploadWorldBuffer(std::unique_ptr<Buffer> &destination, const void *data,
                                   std::size_t bytes, const char *name);
    // Recomputes and uploads the per-frame constants of `slot` (camera, time, colour).
    void writeFrameConstants(u32 slot, const float clearColor[4]);
    void transitionLayout(VkCommandBuffer cmd, VkImage image, VkImageLayout oldLayout,
                          VkImageLayout newLayout);
};
