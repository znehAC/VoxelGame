// ara-engine: command context stub (all logic in VulkanContext for Phase 1)
#include "gpu/CommandContext.h"

void CommandContext::init(VkDevice device, u32 /*queueFamilyIndex*/) {
    m_device = device;
}

void CommandContext::shutdown() {
    m_device = VK_NULL_HANDLE;
}
