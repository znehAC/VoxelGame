#pragma once
// ara-engine: GLFW window wrapper

#include "core/Base.h"
#include "core/Error.h"

// Forward-declare Vulkan handle types (opaque pointers)
// Avoids pulling in full vulkan.h in the header
using VkSurfaceKHR = struct VkSurfaceKHR_T *;
using VkInstance = struct VkInstance_T *;

struct GLFWwindow;

class Window {
  public:
    Window() = default;
    ~Window();

    Result<void> init(u32 width, u32 height, const char *title);
    void shutdown();

    Window(const Window &) = delete;
    Window &operator=(const Window &) = delete;

    void pollEvents();
    bool shouldClose() const;

    GLFWwindow *handle() const { return m_window; }
    void framebufferSize(u32 &width, u32 &height) const;

    // Create a Vulkan surface for this window
    Result<VkSurfaceKHR> createSurface(VkInstance instance) const;

    // GLFW requires these for Vulkan surface creation. Empty when GLFW was never
    // initialised (a headless run), instead of dereferencing a null list.
    static std::vector<const char *> requiredVulkanExtensions();
    static void setErrorCallback();

  private:
    GLFWwindow *m_window = nullptr;
};
