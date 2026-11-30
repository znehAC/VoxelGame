#pragma once
// ara-engine: central Vulkan context — owns instance, device, VMA allocator

#include "core/Base.h"
#include "core/Error.h"
#include "gpu/DeviceFeatures.h"
#include <vulkan/vulkan.h>

// Forward-declare VMA types (defined in vk_mem_alloc.h with VMA_IMPLEMENTATION)
struct VmaAllocator_T;
using VmaAllocator = VmaAllocator_T *;

// Forward
struct GLFWwindow;
class Window;

class VulkanContext {
  public:
    static constexpr u32 kMaxFramesInFlight = 2;
    // Consecutive OUT_OF_DATE acquires (each followed by a swapchain rebuild) a
    // frame start tolerates before the surface is treated as broken. A minimised
    // window is not counted: it waits for the compositor instead.
    static constexpr u32 kMaxAcquireRetries = 3;

    VulkanContext() = default;
    ~VulkanContext();

    // Non-copyable, non-movable (resources own handles)
    VulkanContext(const VulkanContext &) = delete;
    VulkanContext &operator=(const VulkanContext &) = delete;

    // `window` may be nullptr: that is the headless mode — no surface, no
    // swapchain, no VK_KHR_swapchain, and GLFW is never touched.
    Result<void> init(const Window *window, bool enableValidation = true);
    void shutdown();

    bool headless() const { return m_surface == VK_NULL_HANDLE; }

    // ── Accessors ──────────────────────────────────────────────────
    VkInstance instance() const { return m_instance; }
    VkPhysicalDevice physicalDevice() const { return m_physicalDevice; }
    VkDevice device() const { return m_device; }
    VkQueue graphicsQueue() const { return m_graphicsQueue; }
    u32 graphicsQueueFamily() const { return m_gfxQueueFamily; }
    VmaAllocator vmaAllocator() const { return m_vmaAllocator; }
    VkSurfaceKHR surface() const { return m_surface; }

    // ── Frame cycle ─────────────────────────────────────────────────
    u32 currentFrame() const { return m_frameIndex; }
    // Slot of the most recent submit (currentFrame() has already advanced by
    // then). Its images produced the last finished frame; read those back.
    u32 lastSubmittedFrame() const { return m_lastSubmittedFrame; }
    // Acquires a swapchain image and starts the frame's command buffer.
    // VK_ERROR_OUT_OF_DATE_KHR is handled here (recreate + retry, capped): the
    // fence is only reset once an image was acquired, so no frame is left
    // half-started. Fails with ErrorCode::QuitRequested when a quit signal lands
    // during the retry path, and with SwapchainCreationFailed when the surface
    // keeps refusing images after the retry budget — in both cases the caller
    // must not reach endFrame().
    Result<void> beginFrame(u32 &imageIndex);
    void endFrame(u32 imageIndex); // submit + present

    // ── Offscreen (headless) frame cycle ────────────────────────────
    // No acquire, no present, no per-image semaphores: the frame-in-flight fence
    // alone orders the submit. The command buffer comes back recording.
    Result<void> beginOffscreenFrame();
    Result<void> endOffscreenFrame(); // submit + signal the frame fence

    // Blocks until the work submitted by the last endFrame()/endOffscreenFrame()
    // finished. Used before reading a frame back; never inside a frame loop.
    Result<void> waitForFrameCompletion();

    // Records `record` into a transient command buffer and submits it alone,
    // waiting on a fence. The single queue-submit helper for one-off work
    // (capture/readback); frame traffic keeps its own fences and semaphores.
    Result<void> submitOneShot(const std::function<void(VkCommandBuffer)> &record);

    VkCommandBuffer currentCommandBuffer() const;

    // ── Swapchain ───────────────────────────────────────────────────
    VkExtent2D swapchainExtent() const { return m_swapchainExtent; }
    VkFormat swapchainFormat() const { return m_swapchainFormat; }
    VkImageView swapchainImageView(u32 index) const;
    VkImage swapchainImage(u32 index) const;
    u32 swapchainImageCount() const { return m_swapchainImageCount; }

    // Rebuilds the swapchain, its views and its per-image present semaphores.
    // Creates the new swapchain before releasing the old one, so on failure the
    // previous one is still whole; the failure is returned (never swallowed), and
    // the caller must stop presenting instead of continuing with an empty
    // semaphore vector.
    Result<void> recreateSwapchain(const Window &window);

  private:
    // ── Init sub-steps ──────────────────────────────────────────────
    Result<void> createInstance(bool enableValidation, bool hasWindow);
    Result<void> pickPhysicalDevice();
    Result<void> createDevice(const DeviceFeatures &features);
    Result<void> createVmaAllocator();
    Result<void> createSurface(const Window &window);
    Result<void> createSwapchain();
    Result<void> createRenderFinishedSemaphores();
    void destroyRenderFinishedSemaphores();
    // True while the window has a size a surface can present to (a minimised
    // window reports 0x0 and cannot hand out images).
    bool framebufferIsUsable() const;
    Result<void> createSyncObjects();
    Result<void> createCommandPool();

    // ── Handles ─────────────────────────────────────────────────────
    VkInstance m_instance = VK_NULL_HANDLE;
    VkPhysicalDevice m_physicalDevice = VK_NULL_HANDLE;
    VkDevice m_device = VK_NULL_HANDLE;
    VkQueue m_graphicsQueue = VK_NULL_HANDLE;
    u32 m_gfxQueueFamily = 0;
    VmaAllocator m_vmaAllocator = VK_NULL_HANDLE;
    VkSurfaceKHR m_surface = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT m_debugMessenger = VK_NULL_HANDLE;

    // ── Swapchain ───────────────────────────────────────────────────
    VkSwapchainKHR m_swapchain = VK_NULL_HANDLE;
    VkFormat m_swapchainFormat = VK_FORMAT_B8G8R8A8_UNORM;
    VkExtent2D m_swapchainExtent = {};
    u32 m_swapchainImageCount = 0;
    std::vector<VkImage> m_swapchainImages;
    std::vector<VkImageView> m_swapchainViews;
    // One "render finished" semaphore per swapchain image (present waits on the
    // acquired image's own semaphore, not on the frame-in-flight one).
    std::vector<VkSemaphore> m_renderFinished;
    // Present reported the swapchain stale; beginFrame rebuilds it when needed.
    bool m_swapchainStale = false;
    // Window size the swapchain was last rebuilt for, so a surface the
    // compositor reports as permanently suboptimal cannot spin recreations.
    VkExtent2D m_lastRecreateWindowExtent = {};

    // Window that owns m_surface, needed to recreate the swapchain from beginFrame.
    const Window *m_window = nullptr;

    // ── Frame sync (ring buffer) ────────────────────────────────────
    u32 m_frameIndex = 0;
    // Frame slot of the most recent submit, so waitForFrameCompletion() knows
    // which fence to wait on (m_frameIndex has already advanced by then).
    u32 m_lastSubmittedFrame = 0;
    struct FrameData {
        VkCommandPool commandPool = VK_NULL_HANDLE;
        VkCommandBuffer commandBuffer = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;              // CPU waits on this
        VkSemaphore imageAvailable = VK_NULL_HANDLE; // GPU: swapchain → render
    };
    std::array<FrameData, kMaxFramesInFlight> m_frames{};
};
