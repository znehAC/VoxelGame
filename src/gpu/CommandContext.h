#pragma once
// ara-engine: command buffer/pool helper (thin — pools live in VulkanContext)

#include "core/Base.h"
#include <vulkan/vulkan.h>

class CommandContext {
  public:
    CommandContext() = default;

    // Mostly handled by VulkanContext; placeholder for future compute-only pool
    void init(VkDevice device, u32 queueFamilyIndex);
    void shutdown();

    VkDevice device() const { return m_device; }

  private:
    VkDevice m_device = VK_NULL_HANDLE;
};
