// ara-engine: GPU → host image readback

#include "gpu/ImageReadback.h"

#include "core/Log.h"
#include "gpu/Buffer.h"
#include "gpu/VulkanContext.h"

Result<void> ImageReadback::init(VulkanContext &context) {
    m_context = &context;
    return {};
}

void ImageReadback::shutdown() { m_context = nullptr; }

Result<std::vector<u8>> ImageReadback::read(VkImage image, VkExtent2D extent, u32 bytesPerPixel) {
    if (m_context == nullptr || image == VK_NULL_HANDLE || bytesPerPixel == 0) {
        return std::unexpected(ErrorCode::InvalidArgument);
    }

    const VkDeviceSize size = static_cast<VkDeviceSize>(extent.width) * extent.height *
                              static_cast<VkDeviceSize>(bytesPerPixel);

    // Host-visible staging: VMA_MEMORY_USAGE_AUTO needs the host-access flags or
    // the allocation may land in device-local memory that cannot be mapped.
    Buffer staging;
    auto created = staging.create(
        m_context->vmaAllocator(), size, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VMA_MEMORY_USAGE_AUTO,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT,
        "Capture staging");
    if (!created) {
        return std::unexpected(created.error());
    }

    auto submitted = m_context->submitOneShot([&](VkCommandBuffer cmd) {
        VkBufferImageCopy region{};
        region.bufferOffset = 0;
        region.bufferRowLength = 0;   // tightly packed rows
        region.bufferImageHeight = 0; // tightly packed image
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageOffset = {0, 0, 0};
        region.imageExtent = {extent.width, extent.height, 1};
        vkCmdCopyImageToBuffer(cmd, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, staging.buffer(),
                               1, &region);
    });
    if (!submitted) {
        return std::unexpected(submitted.error());
    }

    void *mapped = staging.map();
    if (mapped == nullptr) {
        LOG_ERROR("Could not map the capture staging buffer");
        return std::unexpected(ErrorCode::ReadbackFailed);
    }

    // The GPU wrote it: drop the host caches before reading through the pointer.
    staging.invalidate();

    std::vector<u8> bytes(static_cast<std::size_t>(size));
    std::memcpy(bytes.data(), mapped, bytes.size());
    staging.unmap();
    return bytes;
}
