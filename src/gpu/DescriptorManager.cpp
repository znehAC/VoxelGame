// ara-engine: descriptor manager implementation

#include "gpu/DescriptorManager.h"
#include "core/Base.h"
#include "core/Log.h"

DescriptorManager::~DescriptorManager() { shutdown(); }

void DescriptorManager::init(VkDevice device) {
    m_device = device;

    // Enough for 16 sets: one per frame in flight, with room for the rebuilds a
    // swapchain resize triggers.
    constexpr u32 kMaxSets = 16;

    VkDescriptorPoolSize poolSizes[3]{};
    poolSizes[0].type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    poolSizes[0].descriptorCount = kMaxSets;
    poolSizes[1].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    poolSizes[1].descriptorCount = kMaxSets;
    poolSizes[2].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    poolSizes[2].descriptorCount = kMaxSets * 4; // bindings 2..5

    VkDescriptorPoolCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    info.maxSets = kMaxSets;
    info.poolSizeCount = 3;
    info.pPoolSizes = poolSizes;

    VK_CHECK(vkCreateDescriptorPool(m_device, &info, nullptr, &m_pool));
    LOG_DEBUG("Descriptor pool created");
}

void DescriptorManager::shutdown() {
    if (m_pool && m_device) {
        vkDestroyDescriptorPool(m_device, m_pool, nullptr);
        m_pool = VK_NULL_HANDLE;
    }
}

void DescriptorManager::resetPool() {
    if (m_pool == VK_NULL_HANDLE || m_device == VK_NULL_HANDLE) {
        return;
    }
    VK_CHECK(vkResetDescriptorPool(m_device, m_pool, 0));
}

VkDescriptorSetLayout DescriptorManager::createComputeLayout() {
    // 0: output storage image, 1: frame constants UBO, 2..5: world SSBOs.
    constexpr VkDescriptorType kTypes[ComputeBindings::kCount] = {
        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
    };

    VkDescriptorSetLayoutBinding bindings[ComputeBindings::kCount]{};
    for (u32 i = 0; i < ComputeBindings::kCount; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = kTypes[i];
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }

    VkDescriptorSetLayoutCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    info.bindingCount = ComputeBindings::kCount;
    info.pBindings = bindings;

    VkDescriptorSetLayout layout = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorSetLayout(m_device, &info, nullptr, &layout));
    return layout;
}

VkDescriptorSet DescriptorManager::allocateSet(VkDescriptorSetLayout layout,
                                               const ComputeBindings &bindings) {
    VkDescriptorSetAllocateInfo allocInfo{};
    allocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    allocInfo.descriptorPool = m_pool;
    allocInfo.descriptorSetCount = 1;
    allocInfo.pSetLayouts = &layout;

    VkDescriptorSet set = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateDescriptorSets(m_device, &allocInfo, &set));

    VkDescriptorImageInfo imageInfo{};
    imageInfo.imageView = bindings.outputImage;
    imageInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;

    constexpr u32 kBufferCount = ComputeBindings::kCount - 1;
    const VkBuffer buffers[kBufferCount] = {bindings.frameConstants, bindings.topGrid,
                                            bindings.pool, bindings.occupancy, bindings.headers};
    VkDescriptorBufferInfo bufferInfos[kBufferCount]{};
    VkWriteDescriptorSet writes[ComputeBindings::kCount]{};

    writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[0].dstSet = set;
    writes[0].dstBinding = 0;
    writes[0].descriptorCount = 1;
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    writes[0].pImageInfo = &imageInfo;

    for (u32 i = 0; i < kBufferCount; ++i) {
        bufferInfos[i].buffer = buffers[i];
        bufferInfos[i].offset = 0;
        bufferInfos[i].range = VK_WHOLE_SIZE;

        VkWriteDescriptorSet &write = writes[i + 1];
        write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        write.dstSet = set;
        write.dstBinding = i + 1;
        write.descriptorCount = 1;
        write.descriptorType =
            (i == 0) ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        write.pBufferInfo = &bufferInfos[i];
    }

    vkUpdateDescriptorSets(m_device, ComputeBindings::kCount, writes, 0, nullptr);
    return set;
}
