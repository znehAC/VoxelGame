// ara-engine: Slang compiler implementation

#include "slang/SlangCompiler.h"
#include "core/Log.h"

#include <shader-slang/slang.h>

#include <fstream>
#include <sstream>
#include <vector>

// ── Helpers ───────────────────────────────────────────────────────────

static std::string readFile(std::string_view path) {
    std::ifstream file(std::string(path), std::ios::ate | std::ios::binary);
    if (!file.is_open()) {
        LOG_ERROR("Failed to open shader file: %s", path.data());
        return {};
    }
    size_t fileSize = static_cast<size_t>(file.tellg());
    std::string buffer(fileSize, '\0');
    file.seekg(0);
    file.read(buffer.data(), static_cast<std::streamsize>(fileSize));
    return buffer;
}

// ── SlangCompiler ─────────────────────────────────────────────────────

SlangCompiler::~SlangCompiler() { shutdown(); }

Result<void> SlangCompiler::init() {
    // Create global session
    slang::IGlobalSession *globalSession = nullptr;
    SlangResult result = slang_createGlobalSession(SLANG_API_VERSION, &globalSession);
    if (SLANG_FAILED(result) || !globalSession) {
        LOG_ERROR("Failed to create Slang global session: %d", static_cast<int>(result));
        return std::unexpected(ErrorCode::SlangCompileFailed);
    }
    m_globalSession = globalSession;

    // Create a compilation session targeting SPIR-V via GLSL
    slang::SessionDesc sessionDesc = {};
    slang::TargetDesc targetDesc = {};
    targetDesc.format = SLANG_SPIRV;
    targetDesc.profile = m_globalSession->findProfile("glsl_450");

    sessionDesc.targets = &targetDesc;
    sessionDesc.targetCount = 1;
    sessionDesc.defaultMatrixLayoutMode = SLANG_MATRIX_LAYOUT_COLUMN_MAJOR;

    // Search paths for includes. The first one is absolute and baked in by
    // CMake, so shader sources resolve the same way from any CWD.
    const char *searchPaths[] = {
        ARA_ASSET_SHADER_DIR,
        "assets/shaders/",
        "shaders/",
    };
    sessionDesc.searchPaths = searchPaths;
    sessionDesc.searchPathCount = 3;

    slang::ISession *session = nullptr;
    result = m_globalSession->createSession(sessionDesc, &session);
    if (SLANG_FAILED(result) || !session) {
        LOG_ERROR("Failed to create Slang session: %d", static_cast<int>(result));
        return std::unexpected(ErrorCode::SlangCompileFailed);
    }
    m_session = session;

    LOG_INFO("Slang compiler initialized");
    return {};
}

void SlangCompiler::shutdown() {
    if (m_session) {
        m_session->release();
        m_session = nullptr;
    }
    if (m_globalSession) {
        m_globalSession->release();
        m_globalSession = nullptr;
    }
}

Result<std::vector<u32>> SlangCompiler::compileFile(std::string_view sourcePath,
                                                    std::string_view entryPoint) {
    if (!m_session) {
        return std::unexpected(ErrorCode::SlangCompileFailed);
    }

    // Load source
    std::string source = readFile(sourcePath);
    if (source.empty()) {
        return std::unexpected(ErrorCode::ShaderNotFound);
    }

    // Create a module from source string
    slang::IModule *module =
        m_session->loadModuleFromSourceString("shader", sourcePath.data(), source.c_str(),
                                              nullptr); // diagnostics

    if (!module) {
        LOG_ERROR("Slang: failed to load module from %s", sourcePath.data());
        return std::unexpected(ErrorCode::SlangCompileFailed);
    }

    // ── Create composite component type from the module ─────────
    slang::IComponentType *components[] = {module};
    slang::IComponentType *composed = nullptr;
    {
        slang::IBlob *diagnostics = nullptr;
        SlangResult result =
            m_session->createCompositeComponentType(components, 1, &composed, &diagnostics);

        if (SLANG_FAILED(result)) {
            if (diagnostics) {
                LOG_ERROR("Slang: %s", static_cast<const char *>(diagnostics->getBufferPointer()));
                diagnostics->release();
            }
            module->release();
            return std::unexpected(ErrorCode::SlangCompileFailed);
        }
        if (diagnostics && diagnostics->getBufferSize() > 0) {
            LOG_DEBUG("Slang diag: %s", static_cast<const char *>(diagnostics->getBufferPointer()));
            diagnostics->release();
        }
    }

    // ── Get SPIR-V code (entry point index 0, target index 0) ───
    // For a single-entry-point compute shader, index 0 is sufficient
    slang::IBlob *spvBlob = nullptr;
    {
        slang::IBlob *diagnostics = nullptr;
        SlangResult compileResult =
            composed->getEntryPointCode(0, /*targetIndex=*/0, &spvBlob, &diagnostics);

        if (SLANG_FAILED(compileResult)) {
            if (diagnostics) {
                LOG_ERROR("Slang compile error: %s",
                          static_cast<const char *>(diagnostics->getBufferPointer()));
                diagnostics->release();
            }
            composed->release();
            module->release();
            return std::unexpected(ErrorCode::SlangCompileFailed);
        }

        if (diagnostics && diagnostics->getBufferSize() > 0) {
            LOG_DEBUG("Slang: %s", static_cast<const char *>(diagnostics->getBufferPointer()));
            diagnostics->release();
        }
    }

    if (!spvBlob || spvBlob->getBufferSize() == 0) {
        LOG_ERROR("Slang: empty SPIR-V output for '%s'", entryPoint.data());
        composed->release();
        module->release();
        return std::unexpected(ErrorCode::SlangCompileFailed);
    }

    // Copy SPIR-V data
    size_t spvSize = spvBlob->getBufferSize();
    std::vector<u32> spirv(spvSize / sizeof(u32));
    std::memcpy(spirv.data(), spvBlob->getBufferPointer(), spvSize);

    spvBlob->release();
    composed->release();
    module->release();

    LOG_INFO("Compiled %s:%s → %zu bytes SPIR-V", sourcePath.data(), entryPoint.data(), spvSize);

    return spirv;
}

Result<VkPipeline> SlangCompiler::createComputePipeline(VkDevice device,
                                                        const std::vector<u32> &spirv,
                                                        VkPipelineLayout layout) {
    // Create shader module
    VkShaderModuleCreateInfo smInfo{};
    smInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smInfo.codeSize = spirv.size() * sizeof(u32);
    smInfo.pCode = spirv.data();

    VkShaderModule shaderModule = VK_NULL_HANDLE;
    VkResult result = vkCreateShaderModule(device, &smInfo, nullptr, &shaderModule);
    if (result != VK_SUCCESS) {
        LOG_ERROR("Failed to create shader module: %d", static_cast<int>(result));
        return std::unexpected(ErrorCode::VulkanInitFailed);
    }

    // Create compute pipeline
    VkComputePipelineCreateInfo pipeInfo{};
    pipeInfo.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pipeInfo.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    pipeInfo.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pipeInfo.stage.module = shaderModule;
    pipeInfo.stage.pName = "main"; // Entry point name for Vulkan
    pipeInfo.layout = layout;

    VkPipeline pipeline = VK_NULL_HANDLE;
    result = vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pipeInfo, nullptr, &pipeline);

    // Shader module can be destroyed after pipeline creation
    vkDestroyShaderModule(device, shaderModule, nullptr);

    if (result != VK_SUCCESS) {
        LOG_ERROR("Failed to create compute pipeline: %d", static_cast<int>(result));
        return std::unexpected(ErrorCode::VulkanInitFailed);
    }

    return pipeline;
}

std::vector<u32> SlangCompiler::loadSpirvFromFile(std::string_view path) {
    std::ifstream file(std::string(path), std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        LOG_ERROR("Failed to open SPIR-V file: %s", path.data());
        return {};
    }
    size_t fileSize = static_cast<size_t>(file.tellg());
    std::vector<u32> spirv(fileSize / sizeof(u32));
    file.seekg(0);
    file.read(reinterpret_cast<char *>(spirv.data()), static_cast<std::streamsize>(fileSize));
    LOG_INFO("Loaded SPIR-V: %s (%zu bytes)", path.data(), fileSize);
    return spirv;
}

Result<VkShaderModule> SlangCompiler::createShaderModule(VkDevice device,
                                                         std::string_view sourcePath,
                                                         std::string_view entryPoint) {
    auto spv = compileFile(sourcePath, entryPoint);
    if (!spv)
        return std::unexpected(spv.error());

    VkShaderModuleCreateInfo smInfo{};
    smInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smInfo.codeSize = spv->size() * sizeof(u32);
    smInfo.pCode = spv->data();

    VkShaderModule module = VK_NULL_HANDLE;
    VkResult result = vkCreateShaderModule(device, &smInfo, nullptr, &module);
    if (result != VK_SUCCESS) {
        return std::unexpected(ErrorCode::VulkanInitFailed);
    }
    return module;
}
