#pragma once
// ara-engine: cache for compiled shader modules (future: hot-reload)

#include "core/Base.h"
#include <vulkan/vulkan.h>
#include <unordered_map>
#include <string>

class ShaderRegistry {
public:
    void init(VkDevice device) { m_device = device; }
    void shutdown();

    // Store a compiled pipeline by name
    void insert(std::string_view name, VkPipelineLayout layout, VkPipeline pipeline);

    // Lookup
    VkPipeline       pipeline(std::string_view name) const;
    VkPipelineLayout layout(std::string_view name) const;

private:
    VkDevice m_device = VK_NULL_HANDLE;

    struct Entry {
        VkPipelineLayout layout   = VK_NULL_HANDLE;
        VkPipeline       pipeline = VK_NULL_HANDLE;
    };
    std::unordered_map<std::string, Entry> m_entries;
};
