// ara-engine: GPU buffer implementation

#include "gpu/Buffer.h"
#include "core/Log.h"
#include <utility>

Buffer::~Buffer() { destroy(); }

Buffer::Buffer(Buffer &&other) noexcept
    : m_allocator(std::exchange(other.m_allocator, VK_NULL_HANDLE)),
      m_buffer(std::exchange(other.m_buffer, VK_NULL_HANDLE)),
      m_allocation(std::exchange(other.m_allocation, VK_NULL_HANDLE)),
      m_size(std::exchange(other.m_size, 0)), m_mapped(std::exchange(other.m_mapped, false)),
      m_mappedPtr(std::exchange(other.m_mappedPtr, nullptr)) {}

Buffer &Buffer::operator=(Buffer &&other) noexcept {
    if (this != &other) {
        destroy();
        m_allocator = std::exchange(other.m_allocator, VK_NULL_HANDLE);
        m_buffer = std::exchange(other.m_buffer, VK_NULL_HANDLE);
        m_allocation = std::exchange(other.m_allocation, VK_NULL_HANDLE);
        m_size = std::exchange(other.m_size, 0);
        m_mapped = std::exchange(other.m_mapped, false);
        m_mappedPtr = std::exchange(other.m_mappedPtr, nullptr);
    }
    return *this;
}

Result<void> Buffer::create(VmaAllocator allocator, VkDeviceSize size, VkBufferUsageFlags usage,
                            VmaMemoryUsage memUsage, VmaAllocationCreateFlags allocFlags,
                            const char *name) {
    m_allocator = allocator;
    m_size = size;

    VkBufferCreateInfo bufferInfo{};
    bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bufferInfo.size = size;
    bufferInfo.usage = usage;
    bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo allocInfo{};
    allocInfo.usage = memUsage;
    allocInfo.flags = allocFlags;

    VkResult result =
        vmaCreateBuffer(allocator, &bufferInfo, &allocInfo, &m_buffer, &m_allocation, nullptr);

    if (result != VK_SUCCESS) {
        LOG_ERROR("Failed to create buffer \"%s\": %d", name ? name : "unnamed",
                  static_cast<int>(result));
        return std::unexpected(ErrorCode::OutOfGPUMemory);
    }

    if (name) {
        vmaSetAllocationName(allocator, m_allocation, name);
    }

    return {};
}

void Buffer::destroy() {
    if (m_buffer && m_allocator) {
        if (m_mapped) {
            vmaUnmapMemory(m_allocator, m_allocation);
            m_mapped = false;
        }
        vmaDestroyBuffer(m_allocator, m_buffer, m_allocation);
        m_buffer = VK_NULL_HANDLE;
        m_allocation = VK_NULL_HANDLE;
        m_size = 0;
    }
}

VkDeviceAddress Buffer::deviceAddress() const {
    VkBufferDeviceAddressInfo info{};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    info.buffer = m_buffer;
    VmaAllocatorInfo allocInfo{};
    vmaGetAllocatorInfo(m_allocator, &allocInfo);
    return vkGetBufferDeviceAddress(allocInfo.device, &info);
}

void *Buffer::map() {
    if (!m_mapped) {
        vmaMapMemory(m_allocator, m_allocation, &m_mappedPtr);
        m_mapped = true;
    }
    return m_mappedPtr;
}

void Buffer::unmap() {
    if (m_mapped) {
        vmaUnmapMemory(m_allocator, m_allocation);
        m_mapped = false;
        m_mappedPtr = nullptr;
    }
}

void Buffer::flush(VkDeviceSize offset, VkDeviceSize size) {
    vmaFlushAllocation(m_allocator, m_allocation, offset, size);
}

void Buffer::invalidate(VkDeviceSize offset, VkDeviceSize size) {
    vmaInvalidateAllocation(m_allocator, m_allocation, offset, size);
}
