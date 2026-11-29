// ara-engine: Vulkan feature chain implementation
// Uses extension structs instead of VkPhysicalDeviceVulkan12Features to avoid
// pNext conflicts when the Vulkan loader injects promoted extension structs.

#include "gpu/DeviceFeatures.h"

DeviceFeatures::DeviceFeatures() {
    // Vulkan 1.3 core features
    vk13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    vk13.dynamicRendering  = VK_TRUE;
    vk13.synchronization2  = VK_TRUE;

    // Extension structs for features promoted in 1.2
    // Using these individually avoids pNext conflicts when the loader
    // injects VkPhysicalDeviceTimelineSemaphoreFeatures
    vk12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    vk12.descriptorIndexing                         = VK_TRUE;
    vk12.shaderSampledImageArrayNonUniformIndexing  = VK_TRUE;
    vk12.shaderStorageBufferArrayNonUniformIndexing = VK_TRUE;
    vk12.bufferDeviceAddress                        = VK_TRUE;
    vk12.scalarBlockLayout                          = VK_TRUE;
    // Note: we do NOT set timelineSemaphore via vk12 to avoid conflicts
    // with VkPhysicalDeviceTimelineSemaphoreFeatures injected by the loader
    vk12.pNext = &vk13;
}

const void* DeviceFeatures::buildChain() const {
    return &vk12;
}

DeviceFeatures DeviceFeatures::query(VkPhysicalDevice physDev) {
    DeviceFeatures f;

    VkPhysicalDeviceVulkan13Features supported13{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, .pNext = nullptr};
    VkPhysicalDeviceVulkan12Features supported12{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .pNext = &supported13};

    VkPhysicalDeviceFeatures2 f2{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &supported12};
    vkGetPhysicalDeviceFeatures2(physDev, &f2);

    f.vk13.dynamicRendering    = supported13.dynamicRendering;
    f.vk13.synchronization2    = supported13.synchronization2;
    f.vk12.descriptorIndexing  = supported12.descriptorIndexing;
    f.vk12.bufferDeviceAddress = supported12.bufferDeviceAddress;

    return f;
}
