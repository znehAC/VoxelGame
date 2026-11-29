// ara-engine: GPU image/texture implementation

#include "gpu/Texture.h"
#include "core/Log.h"
#include <utility>

Texture::~Texture() {
    destroy();
}

Texture::Texture(Texture&& other) noexcept
    : m_allocator(std::exchange(other.m_allocator, VK_NULL_HANDLE))
    , m_image(std::exchange(other.m_image, VK_NULL_HANDLE))
    , m_allocation(std::exchange(other.m_allocation, VK_NULL_HANDLE))
    , m_view(std::exchange(other.m_view, VK_NULL_HANDLE))
    , m_format(std::exchange(other.m_format, VK_FORMAT_UNDEFINED))
    , m_width(std::exchange(other.m_width, 0))
    , m_height(std::exchange(other.m_height, 0))
{}

Texture& Texture::operator=(Texture&& other) noexcept {
    if (this != &other) {
        destroy();
        m_allocator  = std::exchange(other.m_allocator, VK_NULL_HANDLE);
        m_image      = std::exchange(other.m_image, VK_NULL_HANDLE);
        m_allocation = std::exchange(other.m_allocation, VK_NULL_HANDLE);
        m_view       = std::exchange(other.m_view, VK_NULL_HANDLE);
        m_format     = std::exchange(other.m_format, VK_FORMAT_UNDEFINED);
        m_width      = std::exchange(other.m_width, 0);
        m_height     = std::exchange(other.m_height, 0);
    }
    return *this;
}

Result<void> Texture::create(
    VmaAllocator allocator,
    u32 width, u32 height,
    VkFormat format,
    VkImageUsageFlags usage,
    const char* name)
{
    m_allocator = allocator;
    m_width     = width;
    m_height    = height;
    m_format    = format;

    VkImageCreateInfo imgInfo{};
    imgInfo.sType       = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    imgInfo.imageType   = VK_IMAGE_TYPE_2D;
    imgInfo.format      = format;
    imgInfo.extent      = {width, height, 1};
    imgInfo.mipLevels   = 1;
    imgInfo.arrayLayers = 1;
    imgInfo.samples     = VK_SAMPLE_COUNT_1_BIT;
    imgInfo.tiling      = VK_IMAGE_TILING_OPTIMAL;
    imgInfo.usage       = usage;
    imgInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    imgInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VmaAllocationCreateInfo allocInfo{};
    allocInfo.usage = VMA_MEMORY_USAGE_AUTO;

    VkResult result = vmaCreateImage(
        allocator, &imgInfo, &allocInfo,
        &m_image, &m_allocation, nullptr);

    if (result != VK_SUCCESS) {
        LOG_ERROR("Failed to create image \"%s\": %d", name ? name : "unnamed", static_cast<int>(result));
        return std::unexpected(ErrorCode::OutOfGPUMemory);
    }

    if (name) {
        vmaSetAllocationName(allocator, m_allocation, name);
    }

    // Create image view
    VkImageViewCreateInfo viewInfo{};
    viewInfo.sType      = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    viewInfo.image      = m_image;
    viewInfo.viewType   = VK_IMAGE_VIEW_TYPE_2D;
    viewInfo.format     = format;
    viewInfo.components = {VK_COMPONENT_SWIZZLE_IDENTITY};
    viewInfo.subresourceRange = {
        .aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT,
        .baseMipLevel   = 0,
        .levelCount     = 1,
        .baseArrayLayer = 0,
        .layerCount     = 1,
    };

    VmaAllocatorInfo vmaInfo{};
    vmaGetAllocatorInfo(allocator, &vmaInfo);
    VK_CHECK(vkCreateImageView(vmaInfo.device, &viewInfo, nullptr, &m_view));

    return {};
}

void Texture::destroy() {
    if (m_allocator && m_allocation) {
        VmaAllocatorInfo vmaInfo{};
        vmaGetAllocatorInfo(m_allocator, &vmaInfo);
        if (m_view) {
            vkDestroyImageView(vmaInfo.device, m_view, nullptr);
            m_view = VK_NULL_HANDLE;
        }
        vmaDestroyImage(m_allocator, m_image, m_allocation);
        m_image      = VK_NULL_HANDLE;
        m_allocation = VK_NULL_HANDLE;
        m_format     = VK_FORMAT_UNDEFINED;
    }
}
