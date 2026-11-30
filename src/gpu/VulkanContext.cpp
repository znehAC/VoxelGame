// ara-engine: Vulkan context implementation
//
// VMA_IMPLEMENTATION is defined here — this is the SINGLE translation unit
// that includes vk_mem_alloc.h with the implementation.

#define VMA_IMPLEMENTATION
#include <vk_mem_alloc.h>

#include "core/Log.h"
#include "gpu/VulkanContext.h"
#include "platform/Window.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <thread>
#include <vector>

// ── Debug messenger (VK_EXT_debug_utils) ──────────────────────────────

static VKAPI_ATTR VkBool32 VKAPI_CALL debugCallback(
    VkDebugUtilsMessageSeverityFlagBitsEXT severity, VkDebugUtilsMessageTypeFlagsEXT /*type*/,
    const VkDebugUtilsMessengerCallbackDataEXT *data, void * /*userData*/) {
    const char *sev = "INFO";
    if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT)
        sev = "ERROR";
    else if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT)
        sev = "WARN";
    else if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_VERBOSE_BIT_EXT)
        sev = "DEBUG";

    LOG_DEBUG("VK[%s] %s", sev, data->pMessage);
    return VK_FALSE;
}

static VkResult createDebugMessenger(VkInstance instance, VkDebugUtilsMessengerEXT *messenger) {
    auto vkCreateDebugUtilsMessengerEXT = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
        vkGetInstanceProcAddr(instance, "vkCreateDebugUtilsMessengerEXT"));
    if (!vkCreateDebugUtilsMessengerEXT)
        return VK_ERROR_EXTENSION_NOT_PRESENT;

    VkDebugUtilsMessengerCreateInfoEXT info{};
    info.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
    info.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
                           VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
    info.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                       VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                       VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
    info.pfnUserCallback = debugCallback;

    return vkCreateDebugUtilsMessengerEXT(instance, &info, nullptr, messenger);
}

static void destroyDebugMessenger(VkInstance instance, VkDebugUtilsMessengerEXT messenger) {
    auto vkDestroyDebugUtilsMessengerEXT = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
        vkGetInstanceProcAddr(instance, "vkDestroyDebugUtilsMessengerEXT"));
    if (vkDestroyDebugUtilsMessengerEXT) {
        vkDestroyDebugUtilsMessengerEXT(instance, messenger, nullptr);
    }
}

// ── VulkanContext ─────────────────────────────────────────────────────

VulkanContext::~VulkanContext() { shutdown(); }

Result<void> VulkanContext::init(const Window *window, bool enableValidation) {
    m_window = window;

    // 1. Instance (window extensions only when there is a window to present to)
    auto r = createInstance(enableValidation, window != nullptr);
    if (!r)
        return r;

    // 2. Surface (windowed only)
    if (window != nullptr) {
        r = createSurface(*window);
        if (!r)
            return r;
    }

    // 3. Physical device
    r = pickPhysicalDevice();
    if (!r)
        return r;

    // 4. Query + create logical device
    DeviceFeatures features = DeviceFeatures::query(m_physicalDevice);
    r = createDevice(features);
    if (!r)
        return r;

    // 5. VMA
    r = createVmaAllocator();
    if (!r)
        return r;

    // 6. Swapchain (windowed only: a headless run renders into its own images)
    if (m_surface != VK_NULL_HANDLE) {
        r = createSwapchain();
        if (!r)
            return r;
    }

    // 7. Sync objects
    r = createSyncObjects();
    if (!r)
        return r;

    // 8. Command pool + buffers
    r = createCommandPool();
    if (!r)
        return r;

    LOG_INFO("VulkanContext initialized successfully (%s)", headless() ? "headless" : "windowed");
    return {};
}

void VulkanContext::shutdown() {
    if (m_device) {
        vkDeviceWaitIdle(m_device);

        for (auto &frame : m_frames) {
            if (frame.commandPool)
                vkDestroyCommandPool(m_device, frame.commandPool, nullptr);
            if (frame.fence)
                vkDestroyFence(m_device, frame.fence, nullptr);
            if (frame.imageAvailable)
                vkDestroySemaphore(m_device, frame.imageAvailable, nullptr);
        }
        m_frames = {};

        destroyRenderFinishedSemaphores();

        for (auto &view : m_swapchainViews) {
            vkDestroyImageView(m_device, view, nullptr);
        }
        m_swapchainViews.clear();
        if (m_swapchain) {
            vkDestroySwapchainKHR(m_device, m_swapchain, nullptr);
        }
        m_swapchain = VK_NULL_HANDLE;

        if (m_vmaAllocator) {
            vmaDestroyAllocator(m_vmaAllocator);
        }
        m_vmaAllocator = VK_NULL_HANDLE;

        if (m_surface) {
            vkDestroySurfaceKHR(m_instance, m_surface, nullptr);
        }
        m_surface = VK_NULL_HANDLE;

        if (m_debugMessenger) {
            destroyDebugMessenger(m_instance, m_debugMessenger);
            m_debugMessenger = VK_NULL_HANDLE;
        }

        vkDestroyDevice(m_device, nullptr);
        m_device = VK_NULL_HANDLE;

        vkDestroyInstance(m_instance, nullptr);
        m_instance = VK_NULL_HANDLE;
    }
    LOG_INFO("VulkanContext shut down");
}

// ── Frame cycle ───────────────────────────────────────────────────────

void VulkanContext::beginFrame(u32 &imageIndex) {
    ARA_ASSERT(m_window != nullptr, "beginFrame called without a window");

    auto &frame = m_frames[m_frameIndex];

    // Last present said the swapchain is stale: rebuild it, but only for a
    // window size we haven't already tried (a surface the compositor reports as
    // permanently suboptimal must not recreate the swapchain every frame).
    if (m_swapchainStale) {
        m_swapchainStale = false;
        u32 width = 0;
        u32 height = 0;
        m_window->framebufferSize(width, height);
        if (width != m_lastRecreateWindowExtent.width ||
            height != m_lastRecreateWindowExtent.height) {
            recreateSwapchain(*m_window);
        }
    }

    // Acquire, recreating and retrying on OUT_OF_DATE. The fence is deliberately
    // not touched here: it stays signalled until an image was acquired, so a
    // failed acquire never leaves a reset fence behind for the next wait.
    for (u32 attempt = 0;; ++attempt) {
        vkWaitForFences(m_device, 1, &frame.fence, VK_TRUE, UINT64_MAX);

        VkResult result = vkAcquireNextImageKHR(m_device, m_swapchain, UINT64_MAX,
                                                frame.imageAvailable, VK_NULL_HANDLE, &imageIndex);
        if (result == VK_ERROR_OUT_OF_DATE_KHR) {
            // Minimised windows bounce here every time: keep the loop from
            // spinning at full speed while the surface has no usable size.
            if (attempt > 0) {
                waitUntilFramebufferIsUsable();
            }
            recreateSwapchain(*m_window);
            continue;
        }
        ARA_ASSERT(result == VK_SUCCESS || result == VK_SUBOPTIMAL_KHR,
                   "Failed to acquire swapchain image");

        if (result == VK_SUBOPTIMAL_KHR) {
            m_swapchainStale = true; // still usable this frame, rebuild after present
        }
        break;
    }

    vkResetFences(m_device, 1, &frame.fence);

    // Reset + begin command buffer
    vkResetCommandPool(m_device, frame.commandPool, 0);
    VkCommandBufferBeginInfo beginInfo{};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(frame.commandBuffer, &beginInfo);
}

void VulkanContext::endFrame(u32 imageIndex) {
    ARA_ASSERT(static_cast<std::size_t>(imageIndex) < m_renderFinished.size(),
               "Swapchain image index out of range");

    auto &frame = m_frames[m_frameIndex];

    // The semaphore the present waits on belongs to the image, not to the frame:
    // several frames in flight may be presenting through different images.
    VkSemaphore renderFinished = m_renderFinished[imageIndex];

    // End command buffer
    vkEndCommandBuffer(frame.commandBuffer);

    // Submit
    VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    VkSubmitInfo submit{};
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit.waitSemaphoreCount = 1;
    submit.pWaitSemaphores = &frame.imageAvailable;
    submit.pWaitDstStageMask = &waitStage;
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &frame.commandBuffer;
    submit.signalSemaphoreCount = 1;
    submit.pSignalSemaphores = &renderFinished;

    VK_CHECK(vkQueueSubmit(m_graphicsQueue, 1, &submit, frame.fence));

    // Present
    VkPresentInfoKHR present{};
    present.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
    present.waitSemaphoreCount = 1;
    present.pWaitSemaphores = &renderFinished;
    present.swapchainCount = 1;
    present.pSwapchains = &m_swapchain;
    present.pImageIndices = &imageIndex;

    VkResult result = vkQueuePresentKHR(m_graphicsQueue, &present);
    if (result == VK_ERROR_OUT_OF_DATE_KHR || result == VK_SUBOPTIMAL_KHR) {
        // Rebuilt by beginFrame before the next acquire, when the window asks
        // for a size the swapchain doesn't have yet.
        LOG_DEBUG("Present returned %s",
                  result == VK_ERROR_OUT_OF_DATE_KHR ? "OUT_OF_DATE" : "SUBOPTIMAL");
        m_swapchainStale = true;
    } else {
        ARA_ASSERT(result == VK_SUCCESS, "Queue present failed");
    }

    m_lastSubmittedFrame = m_frameIndex;
    m_frameIndex = (m_frameIndex + 1) % kMaxFramesInFlight;
}

// ── Offscreen frame cycle ─────────────────────────────────────────────

Result<void> VulkanContext::beginOffscreenFrame() {
    ARA_ASSERT(m_surface == VK_NULL_HANDLE, "beginOffscreenFrame() needs a headless context");

    auto &frame = m_frames[m_frameIndex];

    VkResult result = vkWaitForFences(m_device, 1, &frame.fence, VK_TRUE, UINT64_MAX);
    if (result != VK_SUCCESS) {
        LOG_ERROR("vkWaitForFences failed: %d", static_cast<int>(result));
        return std::unexpected(ErrorCode::VulkanInitFailed);
    }
    result = vkResetFences(m_device, 1, &frame.fence);
    if (result != VK_SUCCESS) {
        LOG_ERROR("vkResetFences failed: %d", static_cast<int>(result));
        return std::unexpected(ErrorCode::VulkanInitFailed);
    }
    result = vkResetCommandPool(m_device, frame.commandPool, 0);
    if (result != VK_SUCCESS) {
        LOG_ERROR("vkResetCommandPool failed: %d", static_cast<int>(result));
        return std::unexpected(ErrorCode::VulkanInitFailed);
    }

    VkCommandBufferBeginInfo beginInfo{};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    result = vkBeginCommandBuffer(frame.commandBuffer, &beginInfo);
    if (result != VK_SUCCESS) {
        LOG_ERROR("vkBeginCommandBuffer failed: %d", static_cast<int>(result));
        return std::unexpected(ErrorCode::VulkanInitFailed);
    }
    return {};
}

Result<void> VulkanContext::endOffscreenFrame() {
    ARA_ASSERT(m_surface == VK_NULL_HANDLE, "endOffscreenFrame() needs a headless context");

    auto &frame = m_frames[m_frameIndex];

    VkResult result = vkEndCommandBuffer(frame.commandBuffer);
    if (result != VK_SUCCESS) {
        LOG_ERROR("vkEndCommandBuffer failed: %d", static_cast<int>(result));
        return std::unexpected(ErrorCode::VulkanInitFailed);
    }

    // No imageAvailable/renderFinished: nothing crosses queues or gets presented,
    // so the frame-in-flight fence is the only thing that orders the frame.
    VkSubmitInfo submit{};
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &frame.commandBuffer;

    result = vkQueueSubmit(m_graphicsQueue, 1, &submit, frame.fence);
    if (result != VK_SUCCESS) {
        LOG_ERROR("vkQueueSubmit failed: %d", static_cast<int>(result));
        return std::unexpected(ErrorCode::VulkanInitFailed);
    }

    m_lastSubmittedFrame = m_frameIndex;
    m_frameIndex = (m_frameIndex + 1) % kMaxFramesInFlight;
    return {};
}

Result<void> VulkanContext::waitForFrameCompletion() {
    VkFence fence = m_frames[m_lastSubmittedFrame].fence;
    VkResult result = vkWaitForFences(m_device, 1, &fence, VK_TRUE, UINT64_MAX);
    if (result != VK_SUCCESS) {
        LOG_ERROR("vkWaitForFences failed while waiting for the frame: %d",
                  static_cast<int>(result));
        return std::unexpected(ErrorCode::ReadbackFailed);
    }
    return {};
}

// ── One-shot submit (capture/readback) ────────────────────────────────

Result<void> VulkanContext::submitOneShot(const std::function<void(VkCommandBuffer)> &record) {
    VkCommandPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    poolInfo.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    poolInfo.queueFamilyIndex = m_gfxQueueFamily;

    VkCommandPool pool = VK_NULL_HANDLE;
    VkResult result = vkCreateCommandPool(m_device, &poolInfo, nullptr, &pool);
    if (result != VK_SUCCESS) {
        LOG_ERROR("vkCreateCommandPool failed for a one-shot submit: %d", static_cast<int>(result));
        return std::unexpected(ErrorCode::ReadbackFailed);
    }

    VkCommandBufferAllocateInfo allocInfo{};
    allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    allocInfo.commandPool = pool;
    allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocInfo.commandBufferCount = 1;

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    result = vkAllocateCommandBuffers(m_device, &allocInfo, &cmd);
    if (result != VK_SUCCESS) {
        LOG_ERROR("vkAllocateCommandBuffers failed: %d", static_cast<int>(result));
        vkDestroyCommandPool(m_device, pool, nullptr);
        return std::unexpected(ErrorCode::ReadbackFailed);
    }

    VkCommandBufferBeginInfo beginInfo{};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;

    VkFenceCreateInfo fenceInfo{};
    fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;

    VkFence fence = VK_NULL_HANDLE;
    result = vkCreateFence(m_device, &fenceInfo, nullptr, &fence);
    if (result == VK_SUCCESS) {
        result = vkBeginCommandBuffer(cmd, &beginInfo);
    }
    if (result == VK_SUCCESS) {
        record(cmd);
        result = vkEndCommandBuffer(cmd);
    }
    if (result == VK_SUCCESS) {
        VkSubmitInfo submit{};
        submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &cmd;
        result = vkQueueSubmit(m_graphicsQueue, 1, &submit, fence);
    }
    if (result == VK_SUCCESS) {
        result = vkWaitForFences(m_device, 1, &fence, VK_TRUE, UINT64_MAX);
    }

    if (fence != VK_NULL_HANDLE) {
        vkDestroyFence(m_device, fence, nullptr);
    }
    vkDestroyCommandPool(m_device, pool, nullptr); // also frees `cmd`

    if (result != VK_SUCCESS) {
        LOG_ERROR("One-shot submit failed: %d", static_cast<int>(result));
        return std::unexpected(ErrorCode::ReadbackFailed);
    }
    return {};
}

void VulkanContext::waitUntilFramebufferIsUsable() {
    if (m_window == nullptr) {
        return;
    }
    u32 width = 0;
    u32 height = 0;
    m_window->framebufferSize(width, height);
    if (width <= 1 || height <= 1) {
        // Minimised (or 1x1): give the compositor a beat before trying again.
        std::this_thread::sleep_for(std::chrono::milliseconds(16));
    }
}

VkCommandBuffer VulkanContext::currentCommandBuffer() const {
    return m_frames[m_frameIndex].commandBuffer;
}

VkImageView VulkanContext::swapchainImageView(u32 index) const {
    return index < m_swapchainViews.size() ? m_swapchainViews[index] : VK_NULL_HANDLE;
}

VkImage VulkanContext::swapchainImage(u32 index) const {
    return index < m_swapchainImages.size() ? m_swapchainImages[index] : VK_NULL_HANDLE;
}

// ── Instance creation ─────────────────────────────────────────────────

Result<void> VulkanContext::createInstance(bool enableValidation, bool hasWindow) {
    u32 apiVersion;
    vkEnumerateInstanceVersion(&apiVersion);
    LOG_INFO("Vulkan instance version: %u.%u.%u", VK_API_VERSION_MAJOR(apiVersion),
             VK_API_VERSION_MINOR(apiVersion), VK_API_VERSION_PATCH(apiVersion));

    ARA_ASSERT(apiVersion >= VK_API_VERSION_1_3, "Vulkan 1.3+ required");

    VkApplicationInfo appInfo{};
    appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    appInfo.pApplicationName = "Ara Engine";
    appInfo.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
    appInfo.pEngineName = "Ara";
    appInfo.engineVersion = VK_MAKE_VERSION(1, 0, 0);
    appInfo.apiVersion = VK_API_VERSION_1_3;

    // Required extensions from GLFW — only a run that opens a window presents to
    // a surface, so a headless instance asks for none of them.
    std::vector<const char *> requiredExtensions;
    if (hasWindow) {
        requiredExtensions = Window::requiredVulkanExtensions();
    }

    // Add debug utils if validation enabled
    if (enableValidation) {
        requiredExtensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    }

    VkInstanceCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    info.pApplicationInfo = &appInfo;
    info.enabledExtensionCount = static_cast<u32>(requiredExtensions.size());
    info.ppEnabledExtensionNames = requiredExtensions.data();

    // Validation layers
    const char *validationLayer = "VK_LAYER_KHRONOS_validation";
    if (enableValidation) {
        // Check if layer is available
        u32 layerCount = 0;
        vkEnumerateInstanceLayerProperties(&layerCount, nullptr);
        std::vector<VkLayerProperties> layers(layerCount);
        vkEnumerateInstanceLayerProperties(&layerCount, layers.data());

        bool found = false;
        for (auto &l : layers) {
            if (std::strcmp(l.layerName, validationLayer) == 0) {
                found = true;
                break;
            }
        }
        if (found) {
            info.enabledLayerCount = 1;
            info.ppEnabledLayerNames = &validationLayer;
            LOG_INFO("Validation layers enabled");
        } else {
            LOG_WARN("Validation layer not found; running without");
        }
    }

    VkResult result = vkCreateInstance(&info, nullptr, &m_instance);
    if (result != VK_SUCCESS) {
        LOG_ERROR("vkCreateInstance failed: %d", static_cast<int>(result));
        return std::unexpected(ErrorCode::VulkanInitFailed);
    }

    // Debug messenger
    if (enableValidation) {
        createDebugMessenger(m_instance, &m_debugMessenger);
    }

    LOG_INFO("Vulkan instance created");
    return {};
}

// ── Physical device selection ─────────────────────────────────────────

Result<void> VulkanContext::pickPhysicalDevice() {
    u32 count = 0;
    vkEnumeratePhysicalDevices(m_instance, &count, nullptr);
    if (count == 0) {
        return std::unexpected(ErrorCode::VulkanInitFailed);
    }

    std::vector<VkPhysicalDevice> devices(count);
    vkEnumeratePhysicalDevices(m_instance, &count, devices.data());

    // Prefer discrete GPU
    for (auto &dev : devices) {
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(dev, &props);

        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
            m_physicalDevice = dev;
            LOG_INFO("Selected discrete GPU: %s", props.deviceName);
            break;
        }
    }

    // Fallback to first device
    if (m_physicalDevice == VK_NULL_HANDLE) {
        m_physicalDevice = devices[0];
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(m_physicalDevice, &props);
        LOG_WARN("No discrete GPU found; using: %s", props.deviceName);
    }

    // Get queue family index
    u32 queueFamilyCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(m_physicalDevice, &queueFamilyCount, nullptr);
    std::vector<VkQueueFamilyProperties> families(queueFamilyCount);
    vkGetPhysicalDeviceQueueFamilyProperties(m_physicalDevice, &queueFamilyCount, families.data());

    m_gfxQueueFamily = ~0u;
    for (u32 i = 0; i < queueFamilyCount; ++i) {
        // Need graphics + compute + present support
        if (families[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) {
            m_gfxQueueFamily = i;
            break;
        }
    }
    ARA_ASSERT(m_gfxQueueFamily != ~0u, "No suitable queue family found");

    // Verify present support on the selected queue family
    if (m_surface != VK_NULL_HANDLE) {
        VkBool32 presentSupport = VK_FALSE;
        vkGetPhysicalDeviceSurfaceSupportKHR(m_physicalDevice, m_gfxQueueFamily, m_surface,
                                             &presentSupport);
        ARA_ASSERT(presentSupport,
                   "Surface does not support presentation on selected queue family");
    }

    return {};
}

// ── Device creation ───────────────────────────────────────────────────

Result<void> VulkanContext::createDevice(const DeviceFeatures &features) {
    // Queue priority
    f32 queuePriority = 1.0f;
    VkDeviceQueueCreateInfo queueInfo{};
    queueInfo.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queueInfo.queueFamilyIndex = m_gfxQueueFamily;
    queueInfo.queueCount = 1;
    queueInfo.pQueuePriorities = &queuePriority;

    // Device extensions: the swapchain one only exists when there is a surface.
    std::vector<const char *> deviceExtensions;
    if (m_surface != VK_NULL_HANDLE) {
        deviceExtensions.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
    }

    VkDeviceCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    info.queueCreateInfoCount = 1;
    info.pQueueCreateInfos = &queueInfo;
    info.enabledExtensionCount = static_cast<u32>(deviceExtensions.size());
    info.ppEnabledExtensionNames = deviceExtensions.data();
    info.pNext = features.buildChain();

    VkResult result = vkCreateDevice(m_physicalDevice, &info, nullptr, &m_device);
    if (result != VK_SUCCESS) {
        LOG_ERROR("vkCreateDevice failed: %d", static_cast<int>(result));
        return std::unexpected(ErrorCode::VulkanInitFailed);
    }

    vkGetDeviceQueue(m_device, m_gfxQueueFamily, 0, &m_graphicsQueue);
    LOG_INFO("Logical device created");
    return {};
}

// ── VMA allocator ─────────────────────────────────────────────────────

Result<void> VulkanContext::createVmaAllocator() {
    VmaAllocatorCreateInfo info{};
    info.vulkanApiVersion = VK_API_VERSION_1_3;
    info.instance = m_instance;
    info.physicalDevice = m_physicalDevice;
    info.device = m_device;

    VkResult result = vmaCreateAllocator(&info, &m_vmaAllocator);
    if (result != VK_SUCCESS) {
        LOG_ERROR("vmaCreateAllocator failed: %d", static_cast<int>(result));
        return std::unexpected(ErrorCode::VulkanInitFailed);
    }
    return {};
}

// ── Surface ───────────────────────────────────────────────────────────

Result<void> VulkanContext::createSurface(const Window &window) {
    auto surfaceResult = window.createSurface(m_instance);
    if (!surfaceResult) {
        return std::unexpected(surfaceResult.error());
    }
    m_surface = *surfaceResult;
    return {};
}

// ── Swapchain ─────────────────────────────────────────────────────────

Result<void> VulkanContext::createSwapchain() {
    VkSurfaceCapabilitiesKHR caps;
    vkGetPhysicalDeviceSurfaceCapabilitiesKHR(m_physicalDevice, m_surface, &caps);

    // Choose format
    u32 formatCount = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(m_physicalDevice, m_surface, &formatCount, nullptr);
    std::vector<VkSurfaceFormatKHR> formats(formatCount);
    vkGetPhysicalDeviceSurfaceFormatsKHR(m_physicalDevice, m_surface, &formatCount, formats.data());

    m_swapchainFormat = VK_FORMAT_B8G8R8A8_UNORM;
    VkColorSpaceKHR colorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    for (auto &fmt : formats) {
        if (fmt.format == VK_FORMAT_B8G8R8A8_UNORM &&
            fmt.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
            m_swapchainFormat = fmt.format;
            colorSpace = fmt.colorSpace;
            break;
        }
    }

    // Choose extent
    m_swapchainExtent = caps.currentExtent;
    if (caps.currentExtent.width == UINT32_MAX) {
        m_swapchainExtent = {1920, 1080};
    }
    m_swapchainExtent.width =
        std::clamp(m_swapchainExtent.width, caps.minImageExtent.width, caps.maxImageExtent.width);
    m_swapchainExtent.height = std::clamp(m_swapchainExtent.height, caps.minImageExtent.height,
                                          caps.maxImageExtent.height);

    // Image count
    u32 imageCount = std::min(caps.minImageCount + 1, caps.maxImageCount);

    VkSwapchainCreateInfoKHR info{};
    info.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
    info.surface = m_surface;
    info.minImageCount = imageCount;
    info.imageFormat = m_swapchainFormat;
    info.imageColorSpace = colorSpace;
    info.imageExtent = m_swapchainExtent;
    info.imageArrayLayers = 1;
    info.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    info.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    info.queueFamilyIndexCount = 1;
    info.pQueueFamilyIndices = &m_gfxQueueFamily;
    info.preTransform = caps.currentTransform;
    info.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    info.presentMode = VK_PRESENT_MODE_FIFO_KHR;
    info.clipped = VK_TRUE;
    info.oldSwapchain = VK_NULL_HANDLE;

    VkResult result = vkCreateSwapchainKHR(m_device, &info, nullptr, &m_swapchain);
    if (result != VK_SUCCESS) {
        LOG_ERROR("vkCreateSwapchainKHR failed: %d", static_cast<int>(result));
        return std::unexpected(ErrorCode::SwapchainCreationFailed);
    }

    // Get images
    vkGetSwapchainImagesKHR(m_device, m_swapchain, &m_swapchainImageCount, nullptr);
    m_swapchainImages.resize(m_swapchainImageCount);
    vkGetSwapchainImagesKHR(m_device, m_swapchain, &m_swapchainImageCount,
                            m_swapchainImages.data());

    // Create image views
    m_swapchainViews.resize(m_swapchainImageCount);
    for (u32 i = 0; i < m_swapchainImageCount; ++i) {
        VkImageViewCreateInfo viewInfo{};
        viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        viewInfo.image = m_swapchainImages[i];
        viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
        viewInfo.format = m_swapchainFormat;
        viewInfo.components = {VK_COMPONENT_SWIZZLE_IDENTITY};
        viewInfo.subresourceRange = {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .baseMipLevel = 0,
            .levelCount = 1,
            .baseArrayLayer = 0,
            .layerCount = 1,
        };
        VK_CHECK(vkCreateImageView(m_device, &viewInfo, nullptr, &m_swapchainViews[i]));
    }

    Result<void> semResult = createRenderFinishedSemaphores();
    if (!semResult) {
        return semResult;
    }

    u32 windowWidth = 0;
    u32 windowHeight = 0;
    if (m_window != nullptr) {
        m_window->framebufferSize(windowWidth, windowHeight);
    }
    m_lastRecreateWindowExtent = {windowWidth, windowHeight};

    LOG_INFO("Swapchain created: %ux%u, %u images", m_swapchainExtent.width,
             m_swapchainExtent.height, m_swapchainImageCount);
    return {};
}

void VulkanContext::recreateSwapchain(const Window &window) {
    // Wait for device to finish
    vkDeviceWaitIdle(m_device);

    u32 windowWidth = 0;
    u32 windowHeight = 0;
    window.framebufferSize(windowWidth, windowHeight);
    m_lastRecreateWindowExtent = {windowWidth, windowHeight};

    // Destroy old swapchain views
    for (auto &view : m_swapchainViews) {
        vkDestroyImageView(m_device, view, nullptr);
    }
    m_swapchainViews.clear();

    // The semaphores follow the images: with the device idle nothing waits on
    // the old ones any more, so they can go and be recreated for the new set.
    destroyRenderFinishedSemaphores();

    VkSwapchainKHR oldSwapchain = m_swapchain;

    // Re-create with new window size
    VkSurfaceCapabilitiesKHR caps;
    vkGetPhysicalDeviceSurfaceCapabilitiesKHR(m_physicalDevice, m_surface, &caps);

    VkExtent2D prevExtent = m_swapchainExtent;
    m_swapchainExtent = caps.currentExtent;
    if (caps.currentExtent.width == UINT32_MAX || caps.currentExtent.height == UINT32_MAX) {
        m_swapchainExtent = prevExtent; // Keep previous extent
    }
    m_swapchainExtent.width = std::max(m_swapchainExtent.width, 1u);
    m_swapchainExtent.height = std::max(m_swapchainExtent.height, 1u);

    VkSwapchainCreateInfoKHR info{};
    info.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
    info.surface = m_surface;
    info.minImageCount = m_swapchainImageCount;
    info.imageFormat = m_swapchainFormat;
    info.imageColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    info.imageExtent = m_swapchainExtent;
    info.imageArrayLayers = 1;
    info.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    info.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    info.queueFamilyIndexCount = 1;
    info.pQueueFamilyIndices = &m_gfxQueueFamily;
    info.preTransform = caps.currentTransform;
    info.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    info.presentMode = VK_PRESENT_MODE_FIFO_KHR;
    info.clipped = VK_TRUE;
    info.oldSwapchain = oldSwapchain;

    vkCreateSwapchainKHR(m_device, &info, nullptr, &m_swapchain);
    vkDestroySwapchainKHR(m_device, oldSwapchain, nullptr);

    // Re-acquire images
    vkGetSwapchainImagesKHR(m_device, m_swapchain, &m_swapchainImageCount, nullptr);
    m_swapchainImages.resize(m_swapchainImageCount);
    vkGetSwapchainImagesKHR(m_device, m_swapchain, &m_swapchainImageCount,
                            m_swapchainImages.data());

    // Re-create views
    m_swapchainViews.resize(m_swapchainImageCount);
    for (u32 i = 0; i < m_swapchainImageCount; ++i) {
        VkImageViewCreateInfo viewInfo{};
        viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        viewInfo.image = m_swapchainImages[i];
        viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
        viewInfo.format = m_swapchainFormat;
        viewInfo.components = {VK_COMPONENT_SWIZZLE_IDENTITY};
        viewInfo.subresourceRange = {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .baseMipLevel = 0,
            .levelCount = 1,
            .baseArrayLayer = 0,
            .layerCount = 1,
        };
        VK_CHECK(vkCreateImageView(m_device, &viewInfo, nullptr, &m_swapchainViews[i]));
    }

    Result<void> semResult = createRenderFinishedSemaphores();
    if (!semResult) {
        LOG_ERROR("Failed to recreate present semaphores: %s", errorString(semResult.error()));
        return;
    }
    m_swapchainStale = false;

    LOG_INFO("Swapchain recreated: %ux%u", m_swapchainExtent.width, m_swapchainExtent.height);
}

// ── Per-image present semaphores ──────────────────────────────────────

Result<void> VulkanContext::createRenderFinishedSemaphores() {
    VkSemaphoreCreateInfo semInfo{};
    semInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;

    m_renderFinished.assign(m_swapchainImageCount, VK_NULL_HANDLE);
    for (auto &semaphore : m_renderFinished) {
        VkResult result = vkCreateSemaphore(m_device, &semInfo, nullptr, &semaphore);
        if (result != VK_SUCCESS) {
            LOG_ERROR("vkCreateSemaphore failed: %d", static_cast<int>(result));
            destroyRenderFinishedSemaphores();
            return std::unexpected(ErrorCode::VulkanInitFailed);
        }
    }
    return {};
}

void VulkanContext::destroyRenderFinishedSemaphores() {
    if (m_device == VK_NULL_HANDLE) {
        m_renderFinished.clear();
        return;
    }
    for (auto &semaphore : m_renderFinished) {
        if (semaphore != VK_NULL_HANDLE) {
            vkDestroySemaphore(m_device, semaphore, nullptr);
        }
    }
    m_renderFinished.clear();
}

// ── Sync objects ──────────────────────────────────────────────────────

Result<void> VulkanContext::createSyncObjects() {
    VkFenceCreateInfo fenceInfo{};
    fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    fenceInfo.flags = VK_FENCE_CREATE_SIGNALED_BIT; // Ready on frame 0

    VkSemaphoreCreateInfo semInfo{};
    semInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;

    for (auto &frame : m_frames) {
        VK_CHECK(vkCreateFence(m_device, &fenceInfo, nullptr, &frame.fence));
        VK_CHECK(vkCreateSemaphore(m_device, &semInfo, nullptr, &frame.imageAvailable));
    }
    return {};
}

// ── Command pool ──────────────────────────────────────────────────────

Result<void> VulkanContext::createCommandPool() {
    VkCommandPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    poolInfo.queueFamilyIndex = m_gfxQueueFamily;

    for (auto &frame : m_frames) {
        VK_CHECK(vkCreateCommandPool(m_device, &poolInfo, nullptr, &frame.commandPool));

        VkCommandBufferAllocateInfo allocInfo{};
        allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        allocInfo.commandPool = frame.commandPool;
        allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocInfo.commandBufferCount = 1;

        VK_CHECK(vkAllocateCommandBuffers(m_device, &allocInfo, &frame.commandBuffer));
    }
    return {};
}
