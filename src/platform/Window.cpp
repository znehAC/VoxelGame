// ara-engine: GLFW window implementation

#include "platform/Window.h"
#include "core/Log.h"

#define GLFW_INCLUDE_VULKAN
#include <GLFW/glfw3.h>

static void glfwErrorCallback(int error, const char *description) {
    LOG_ERROR("GLFW error %d: %s", error, description);
}

void Window::setErrorCallback() { glfwSetErrorCallback(glfwErrorCallback); }

Result<void> Window::init(u32 width, u32 height, const char *title) {
    if (!glfwInit()) {
        return std::unexpected(ErrorCode::WindowCreationFailed);
    }

    // No OpenGL context
    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    glfwWindowHint(GLFW_RESIZABLE, GLFW_TRUE);

    m_window = glfwCreateWindow(static_cast<int>(width), static_cast<int>(height), title, nullptr,
                                nullptr);

    if (!m_window) {
        glfwTerminate();
        return std::unexpected(ErrorCode::WindowCreationFailed);
    }

    LOG_INFO("Window created: %ux%u \"%s\"", width, height, title);
    return {};
}

void Window::shutdown() {
    if (m_window) {
        glfwDestroyWindow(m_window);
        m_window = nullptr;
    }
    glfwTerminate();
}

Window::~Window() { shutdown(); }

void Window::pollEvents() { glfwPollEvents(); }

bool Window::shouldClose() const { return glfwWindowShouldClose(m_window) != 0; }

void Window::framebufferSize(u32 &width, u32 &height) const {
    int w, h;
    glfwGetFramebufferSize(m_window, &w, &h);
    width = static_cast<u32>(std::max(w, 1));
    height = static_cast<u32>(std::max(h, 1));
}

Result<VkSurfaceKHR> Window::createSurface(VkInstance instance) const {
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    VkResult result = glfwCreateWindowSurface(instance, m_window, nullptr, &surface);
    if (result != VK_SUCCESS) {
        LOG_ERROR("Failed to create window surface: VkResult=%d", static_cast<int>(result));
        return std::unexpected(ErrorCode::SurfaceCreationFailed);
    }
    return surface;
}

std::vector<const char *> Window::requiredVulkanExtensions() {
    u32 count = 0;
    const char **extensions = glfwGetRequiredInstanceExtensions(&count);
    if (extensions == nullptr || count == 0) {
        // GLFW is not initialised (or has no Vulkan support): a surface cannot
        // be created anyway, so there is nothing to ask the loader for.
        return {};
    }
    return {extensions, extensions + count};
}
