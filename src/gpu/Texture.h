#pragma once
// ara-engine: VMA-backed GPU image wrapper (for storage images, textures)

#include "core/Base.h"
#include "core/Error.h"
#include <vulkan/vulkan.h>
#include <vk_mem_alloc.h>

class Texture {
public:
    Texture() = default;
    ~Texture();

    Texture(Texture&&) noexcept;
    Texture& operator=(Texture&&) noexcept;
    Texture(const Texture&) = delete;
    Texture& operator=(const Texture&) = delete;

    Result<void> create(
        VmaAllocator allocator,
        u32 width, u32 height,
        VkFormat format,
        VkImageUsageFlags usage,
        const char* name = nullptr);

    void destroy();

    [[nodiscard]] VkImage      image()     const { return m_image; }
    [[nodiscard]] VkImageView  imageView() const { return m_view; }
    [[nodiscard]] VkFormat     format()    const { return m_format; }
    [[nodiscard]] VkExtent2D   extent()    const { return {m_width, m_height}; }

private:
    VmaAllocator    m_allocator    = VK_NULL_HANDLE;
    VkImage         m_image        = VK_NULL_HANDLE;
    VmaAllocation   m_allocation   = VK_NULL_HANDLE;
    VkImageView     m_view         = VK_NULL_HANDLE;
    VkFormat        m_format       = VK_FORMAT_UNDEFINED;
    u32             m_width        = 0;
    u32             m_height       = 0;
};
