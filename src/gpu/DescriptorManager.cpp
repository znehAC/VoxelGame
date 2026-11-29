// ara-engine: descriptor manager implementation

#include "gpu/DescriptorManager.h"
#include "core/Base.h"
#include "core/Log.h"

DescriptorManager::~DescriptorManager() { shutdown(); }

void DescriptorManager::init(VkDevice device) {
    m_device = device;

    // Create a descriptor pool — enough for one storage image per frame in flight
    VkDescriptorPoolSize poolSize{};
    poolSize.type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    poolSize.descriptorCount = 16;

    VkDescriptorPoolCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    info.maxSets = 16;
    info.poolSizeCount = 1;
    info.pPoolSizes = &poolSize;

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
    // Binding 0: storage image (the output texture the compute shader writes to)
    VkDescriptorSetLayoutBinding bindings[1]{};
    bindings[0].binding = 0;
    bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    bindings[0].descriptorCount = 1;
    bindings[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

    VkDescriptorSetLayoutCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    info.bindingCount = 1;
    info.pBindings = bindings;

    VkDescriptorSetLayout layout = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorSetLayout(m_device, &info, nullptr, &layout));
    return layout;
}

VkDescriptorSet DescriptorManager::allocateSet(VkDescriptorSetLayout layout,
                                               VkImageView storageImageView) {
    VkDescriptorSetAllocateInfo allocInfo{};
    allocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    allocInfo.descriptorPool = m_pool;
    allocInfo.descriptorSetCount = 1;
    allocInfo.pSetLayouts = &layout;

    VkDescriptorSet set = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateDescriptorSets(m_device, &allocInfo, &set));

    // Write the descriptor
    VkDescriptorImageInfo imageInfo{};
    imageInfo.imageView = storageImageView;
    imageInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;

    VkWriteDescriptorSet write{};
    write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write.dstSet = set;
    write.dstBinding = 0;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    write.pImageInfo = &imageInfo;

    vkUpdateDescriptorSets(m_device, 1, &write, 0, nullptr);
    return set;
}
