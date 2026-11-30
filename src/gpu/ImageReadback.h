#pragma once
// ara-engine: GPU → host image readback (staging buffer + one-shot copy)

#include "core/Base.h"
#include "core/Error.h"
#include <vulkan/vulkan.h>

class VulkanContext;

// Copies a GPU image into host memory through a host-visible staging buffer.
//
// Preconditions, both on the caller:
//   1. the image is already in VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, and
//   2. every GPU write to it has completed
//      (VulkanContext::waitForFrameCompletion() before the call).
// The bytes come back tightly packed and top-down, in the image's own texel
// format (R16G16B16A16_SFLOAT => 8 bytes per pixel).
class ImageReadback {
  public:
    Result<void> init(VulkanContext &context);
    void shutdown();

    Result<std::vector<u8>> read(VkImage image, VkExtent2D extent, u32 bytesPerPixel);

  private:
    VulkanContext *m_context = nullptr;
};
