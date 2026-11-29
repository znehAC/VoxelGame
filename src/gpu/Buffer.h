#pragma once
// ara-engine: VMA-backed GPU buffer wrapper

#include "core/Base.h"
#include "core/Error.h"
#include <vulkan/vulkan.h>
#include <vk_mem_alloc.h>

class Buffer {
public:
    Buffer() = default;
    ~Buffer();

    Buffer(Buffer&&) noexcept;
    Buffer& operator=(Buffer&&) noexcept;
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    Result<void> create(
        VmaAllocator allocator,
        VkDeviceSize size,
        VkBufferUsageFlags usage,
        VmaMemoryUsage memUsage,
        const char* name = nullptr);

    void destroy();

    [[nodiscard]] VkBuffer       buffer()       const { return m_buffer; }
    [[nodiscard]] VmaAllocation  allocation()   const { return m_allocation; }
    [[nodiscard]] VkDeviceSize   size()         const { return m_size; }
    [[nodiscard]] VkDeviceAddress deviceAddress() const;

    // Map for CPU access (staging buffers only)
    void*  map();
    void   unmap();
    void   flush(VkDeviceSize offset = 0, VkDeviceSize size = VK_WHOLE_SIZE);

private:
    VmaAllocator  m_allocator  = VK_NULL_HANDLE;
    VkBuffer      m_buffer     = VK_NULL_HANDLE;
    VmaAllocation m_allocation = VK_NULL_HANDLE;
    VkDeviceSize  m_size       = 0;
    bool          m_mapped     = false;
    void*         m_mappedPtr  = nullptr;
};
