#pragma once
// ara-engine: Slang shader compiler wrapper
// Uses the Slang C API from /opt/shader-slang-bin to compile .slang → SPIR-V

#include "core/Base.h"
#include "core/Error.h"
#include <shader-slang/slang.h>
#include <vulkan/vulkan.h>

class SlangCompiler {
  public:
    SlangCompiler() = default;
    ~SlangCompiler();

    SlangCompiler(const SlangCompiler &) = delete;
    SlangCompiler &operator=(const SlangCompiler &) = delete;

    Result<void> init();
    void shutdown();

    // Compile a .slang source file to SPIR-V
    // Returns a vector of uint32_t SPIR-V words
    Result<std::vector<u32>> compileFile(std::string_view sourcePath, std::string_view entryPoint);

    // Create a Vulkan compute pipeline from a compiled shader
    Result<VkPipeline> createComputePipeline(VkDevice device, const std::vector<u32> &spirv,
                                             VkPipelineLayout layout);

    // Convenience: compile file + create shader module in one call
    Result<VkShaderModule> createShaderModule(VkDevice device, std::string_view sourcePath,
                                              std::string_view entryPoint);

    // Load pre-compiled SPIR-V from a binary file
    static std::vector<u32> loadSpirvFromFile(std::string_view path);

  private:
    slang::IGlobalSession *m_globalSession = nullptr;
    slang::ISession *m_session = nullptr;
};
