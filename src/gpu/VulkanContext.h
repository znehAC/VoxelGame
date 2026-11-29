#pragma once
// ara-engine: central Vulkan context — owns instance, device, VMA allocator

#include "core/Base.h"
#include "core/Error.h"
#include "gpu/DeviceFeatures.h"
#include <vulkan/vulkan.h>

// Forward-declare VMA types (defined in vk_mem_alloc.h with VMA_IMPLEMENTATION)
struct VmaAllocator_T;
using VmaAllocator = VmaAllocator_T*;

// Forward
struct GLFWwindow;
class Window;

class VulkanContext {
public:
    static constexpr u32 kMaxFramesInFlight = 2;

    VulkanContext() = default;
    ~VulkanContext();

    // Non-copyable, non-movable (resources own handles)
    VulkanContext(const VulkanContext&) = delete;
    VulkanContext& operator=(const VulkanContext&) = delete;

    Result<void> init(const Window& window, bool enableValidation = true);
    void shutdown();

    // ── Accessors ──────────────────────────────────────────────────
    VkInstance       instance()       const { return m_instance; }
    VkPhysicalDevice physicalDevice() const { return m_physicalDevice; }
    VkDevice         device()         const { return m_device; }
    VkQueue          graphicsQueue()  const { return m_graphicsQueue; }
    u32              graphicsQueueFamily() const { return m_gfxQueueFamily; }
    VmaAllocator     vmaAllocator()   const { return m_vmaAllocator; }
    VkSurfaceKHR     surface()        const { return m_surface; }

    // ── Frame cycle ─────────────────────────────────────────────────
    u32  currentFrame() const { return m_frameIndex; }
    void beginFrame(u32& imageIndex);  // acquire swapchain image
    void endFrame(u32 imageIndex);     // submit + present

    VkCommandBuffer currentCommandBuffer() const;

    // ── Swapchain ───────────────────────────────────────────────────
    VkExtent2D swapchainExtent() const { return m_swapchainExtent; }
    VkFormat   swapchainFormat() const { return m_swapchainFormat; }
    VkImageView swapchainImageView(u32 index) const;
    VkImage     swapchainImage(u32 index) const;
    u32        swapchainImageCount() const { return m_swapchainImageCount; }

    void recreateSwapchain(const Window& window);

private:
    // ── Init sub-steps ──────────────────────────────────────────────
    Result<void> createInstance(bool enableValidation);
    Result<void> pickPhysicalDevice();
    Result<void> createDevice(const DeviceFeatures& features);
    Result<void> createVmaAllocator();
    Result<void> createSurface(const Window& window);
    Result<void> createSwapchain();
    Result<void> createSyncObjects();
    Result<void> createCommandPool();

    // ── Handles ─────────────────────────────────────────────────────
    VkInstance               m_instance         = VK_NULL_HANDLE;
    VkPhysicalDevice         m_physicalDevice   = VK_NULL_HANDLE;
    VkDevice                 m_device           = VK_NULL_HANDLE;
    VkQueue                  m_graphicsQueue    = VK_NULL_HANDLE;
    u32                      m_gfxQueueFamily   = 0;
    VmaAllocator             m_vmaAllocator     = VK_NULL_HANDLE;
    VkSurfaceKHR             m_surface          = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT m_debugMessenger   = VK_NULL_HANDLE;

    // ── Swapchain ───────────────────────────────────────────────────
    VkSwapchainKHR           m_swapchain        = VK_NULL_HANDLE;
    VkFormat                 m_swapchainFormat  = VK_FORMAT_B8G8R8A8_UNORM;
    VkExtent2D               m_swapchainExtent  = {};
    u32                      m_swapchainImageCount = 0;
    std::vector<VkImage>     m_swapchainImages;
    std::vector<VkImageView> m_swapchainViews;

    // ── Frame sync (ring buffer) ────────────────────────────────────
    u32 m_frameIndex = 0;
    struct FrameData {
        VkCommandPool   commandPool   = VK_NULL_HANDLE;
        VkCommandBuffer commandBuffer = VK_NULL_HANDLE;
        VkFence         fence         = VK_NULL_HANDLE;  // CPU waits on this
        VkSemaphore     imageAvailable = VK_NULL_HANDLE;  // GPU: swapchain → render
        VkSemaphore     renderFinished = VK_NULL_HANDLE;  // GPU: render → present
    };
    std::array<FrameData, kMaxFramesInFlight> m_frames{};
};
