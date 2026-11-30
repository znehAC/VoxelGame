#pragma once
// ara-engine: VMA-backed GPU buffer wrapper

#include "core/Base.h"
#include "core/Error.h"
#include <vk_mem_alloc.h>
#include <vulkan/vulkan.h>

class Buffer {
  public:
    Buffer() = default;
    ~Buffer();

    Buffer(Buffer &&) noexcept;
    Buffer &operator=(Buffer &&) noexcept;
    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;

    // `allocFlags` carries VMA allocation flags (e.g. the host-access bits of a
    // staging buffer). Default keeps the plain device-local behaviour.
    Result<void> create(VmaAllocator allocator, VkDeviceSize size, VkBufferUsageFlags usage,
                        VmaMemoryUsage memUsage, VmaAllocationCreateFlags allocFlags = 0,
                        const char *name = nullptr);

    void destroy();

    [[nodiscard]] VkBuffer buffer() const { return m_buffer; }
    [[nodiscard]] VmaAllocation allocation() const { return m_allocation; }
    [[nodiscard]] VkDeviceSize size() const { return m_size; }
    [[nodiscard]] VkDeviceAddress deviceAddress() const;

    // Map for CPU access (staging buffers only)
    void *map();
    void unmap();
    // After the GPU wrote into the buffer: flush that range to host memory.
    void flush(VkDeviceSize offset = 0, VkDeviceSize size = VK_WHOLE_SIZE);
    // Before the CPU reads what the GPU wrote: invalidate the host caches.
    void invalidate(VkDeviceSize offset = 0, VkDeviceSize size = VK_WHOLE_SIZE);

  private:
    VmaAllocator m_allocator = VK_NULL_HANDLE;
    VkBuffer m_buffer = VK_NULL_HANDLE;
    VmaAllocation m_allocation = VK_NULL_HANDLE;
    VkDeviceSize m_size = 0;
    bool m_mapped = false;
    void *m_mappedPtr = nullptr;
};
