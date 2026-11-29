// ara-engine: shader registry implementation

#include "slang/ShaderRegistry.h"
#include "core/Log.h"

void ShaderRegistry::shutdown() {
    for (auto &[name, entry] : m_entries) {
        if (entry.pipeline)
            vkDestroyPipeline(m_device, entry.pipeline, nullptr);
        if (entry.layout)
            vkDestroyPipelineLayout(m_device, entry.layout, nullptr);
    }
    m_entries.clear();
}

void ShaderRegistry::insert(std::string_view name, VkPipelineLayout layout, VkPipeline pipeline) {
    Entry e{layout, pipeline};
    m_entries[std::string(name)] = e;
}

VkPipeline ShaderRegistry::pipeline(std::string_view name) const {
    auto it = m_entries.find(std::string(name));
    return it != m_entries.end() ? it->second.pipeline : VK_NULL_HANDLE;
}

VkPipelineLayout ShaderRegistry::layout(std::string_view name) const {
    auto it = m_entries.find(std::string(name));
    return it != m_entries.end() ? it->second.layout : VK_NULL_HANDLE;
}
