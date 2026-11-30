#pragma once
// ara-engine: descriptor set management for the compute render

#include "core/Base.h"
#include <vulkan/vulkan.h>

// Bindings of the single compute set (set 0). The order is the contract with
// assets/shaders/*.slang: output image, frame constants, world buffers, then the
// G-buffer (visibility writes 6..9, shade reads them).
struct ComputeBindings {
    VkImageView outputImage = VK_NULL_HANDLE; // 0: storage image (RGBA16F)
    VkBuffer frameConstants = VK_NULL_HANDLE; // 1: uniform buffer (FrameConstants)
    VkBuffer topGrid = VK_NULL_HANDLE;        // 2: brick index ring, 128^3 u32
    VkBuffer pool = VK_NULL_HANDLE;           // 3: brick voxel pool, 2 voxels per u32
    VkBuffer occupancy = VK_NULL_HANDLE;      // 4: 512 bits per brick
    VkBuffer headers = VK_NULL_HANDLE;        // 5: BrickHeader[capacity]
    VkImageView gDepth = VK_NULL_HANDLE;      // 6: R32F, linear view depth
    VkImageView gDistance = VK_NULL_HANDLE;   // 7: R32F, euclidean distance
    VkImageView gNormal = VK_NULL_HANDLE;     // 8: A2B10G10R10_UNORM, normal + face axis
    VkImageView gMaterial = VK_NULL_HANDLE;   // 9: R16_UINT, voxel id

    static constexpr u32 kImageCount = 5;  // bindings 0, 6, 7, 8, 9
    static constexpr u32 kBufferCount = 5; // bindings 1..5 (1 uniform, 4 storage)
    static constexpr u32 kCount = kImageCount + kBufferCount; // 10
};

class DescriptorManager {
  public:
    DescriptorManager() = default;
    ~DescriptorManager();

    void init(VkDevice device);
    void shutdown();

    // Frees every set allocated from the pool (their handles become invalid).
    // Call it when the device is idle and the sets are about to be re-created.
    void resetPool();

    // Layout for the compute set: one storage image, one uniform buffer and four
    // storage buffers, all visible to the compute stage.
    VkDescriptorSetLayout createComputeLayout();

    // Allocate and update a descriptor set pointing at the given resources.
    VkDescriptorSet allocateSet(VkDescriptorSetLayout layout, const ComputeBindings &bindings);

    VkDescriptorPool pool() const { return m_pool; }

  private:
    VkDevice m_device = VK_NULL_HANDLE;
    VkDescriptorPool m_pool = VK_NULL_HANDLE;
};
