// ara-engine: Vulkan feature chain implementation
// A single chain: VkPhysicalDeviceVulkan12Features -> VkPhysicalDeviceVulkan13Features.
// The promoted extension structs (VkPhysicalDeviceTimelineSemaphoreFeatures and
// friends) are never chained next to the Vulkan12 struct: that mix trips
// VUID-VkDeviceCreateInfo-pNext-02830.

#include "gpu/DeviceFeatures.h"

DeviceFeatures::DeviceFeatures() {
    // Vulkan 1.3 core features
    vk13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    vk13.dynamicRendering = VK_TRUE;
    vk13.synchronization2 = VK_TRUE;

    // Vulkan 1.2 features, all in the promoted struct — timelineSemaphore included
    vk12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    vk12.descriptorIndexing = VK_TRUE;
    vk12.shaderSampledImageArrayNonUniformIndexing = VK_TRUE;
    vk12.shaderStorageBufferArrayNonUniformIndexing = VK_TRUE;
    vk12.bufferDeviceAddress = VK_TRUE;
    vk12.scalarBlockLayout = VK_TRUE;
    vk12.timelineSemaphore = VK_TRUE;
}

// The chain points at this object's own vk13 member. A copy of DeviceFeatures
// copies that pointer still aimed at the source object — which only "works"
// while the source outlives the copy and the compiler happens not to move
// anything. Relinking at the moment of use makes the lifetime explicit: pass a
// local that lives through vkCreateDevice and let this method repair the chain.
const void *DeviceFeatures::buildChain() {
    vk12.pNext = &vk13;
    return &vk12;
}

DeviceFeatures DeviceFeatures::query(VkPhysicalDevice physDev) {
    DeviceFeatures f;

    VkPhysicalDeviceVulkan13Features supported13{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, .pNext = nullptr};
    VkPhysicalDeviceVulkan12Features supported12{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .pNext = &supported13};

    VkPhysicalDeviceFeatures2 f2{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
                                 .pNext = &supported12};
    vkGetPhysicalDeviceFeatures2(physDev, &f2);

    f.vk13.dynamicRendering = supported13.dynamicRendering;
    f.vk13.synchronization2 = supported13.synchronization2;
    f.vk12.descriptorIndexing = supported12.descriptorIndexing;
    f.vk12.bufferDeviceAddress = supported12.bufferDeviceAddress;
    f.vk12.timelineSemaphore = supported12.timelineSemaphore;

    return f;
}
