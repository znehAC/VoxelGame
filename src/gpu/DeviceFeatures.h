#pragma once
// ara-engine: Vulkan 1.3 feature chain setup

#include "core/Base.h"
#include <vulkan/vulkan.h>

struct DeviceFeatures {
    // Vulkan 1.3 core features — all promoted extensions handled via these
    VkPhysicalDeviceVulkan13Features vk13{};
    VkPhysicalDeviceVulkan12Features vk12{};

    DeviceFeatures();

    // Build the pNext chain for VkDeviceCreateInfo.
    // Non-const on purpose: the chain stores a pointer into this object
    // (vk12.pNext = &vk13), so every copy has to be relinked here before use.
    // Do not rely on copy elision/NRVO to keep that pointer valid.
    const void *buildChain();

    // Query supported features from a physical device
    static DeviceFeatures query(VkPhysicalDevice physDev);
};
