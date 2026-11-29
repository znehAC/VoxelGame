#pragma once
// ara-engine: descriptor set management for bindless compute

#include "core/Base.h"
#include <vulkan/vulkan.h>

class DescriptorManager {
  public:
    DescriptorManager() = default;
    ~DescriptorManager();

    void init(VkDevice device);
    void shutdown();

    // Frees every set allocated from the pool (their handles become invalid).
    // Call it when the device is idle and the sets are about to be re-created.
    void resetPool();

    // Create a descriptor set layout for a single storage image + push constants
    VkDescriptorSetLayout createComputeLayout();

    // Allocate and update a descriptor set pointing at the given storage image
    VkDescriptorSet allocateSet(VkDescriptorSetLayout layout, VkImageView storageImageView);

    VkDescriptorPool pool() const { return m_pool; }

  private:
    VkDevice m_device = VK_NULL_HANDLE;
    VkDescriptorPool m_pool = VK_NULL_HANDLE;
};
