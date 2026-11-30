// ara-engine: application implementation (two-pass compute: visibility into a G-buffer, then shade)

#include "app/Application.h"
#include "core/Log.h"
#include "core/Png.h"
#include "core/Signals.h"
#include "gpu/Buffer.h"
#include "gpu/DescriptorManager.h"
#include "gpu/ImageReadback.h"
#include "gpu/Texture.h"
#include "gpu/VulkanContext.h"
#include "platform/Timer.h"
#include "platform/Window.h"
#include "slang/ShaderRegistry.h"
#include "slang/SlangCompiler.h"
#include "world/BrickMap.h"
#include "world/Terrain.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <utility>

// ── Construction / Destruction ────────────────────────────────────────

Application::Application() = default;

Application::~Application() { shutdown(); }

namespace {
const char *modeName(RunMode mode) {
    switch (mode) {
    case RunMode::Windowed:
        return "windowed";
    case RunMode::Headless:
        return "headless";
    case RunMode::Mcp:
        return "mcp";
    }
    return "unknown";
}
} // namespace

static_assert(Application::kFrameSlots == VulkanContext::kMaxFramesInFlight,
              "Application::kFrameSlots must match the Vulkan frame ring size");

Result<void> Application::init(const ApplicationConfig &config) {
    m_config = config;

    LOG_INFO("=== Ara Engine: Voxel Terrain (%s) ===", modeName(m_config.mode));

    if (!m_config.headless()) {
        auto r = initWindow();
        if (!r)
            return r;
    }
    auto r = initVulkan();
    if (!r)
        return r;
    r = initSlang();
    if (!r)
        return r;
    r = initOutputImage();
    if (!r)
        return r;
    r = initGbuffers();
    if (!r)
        return r;
    r = initWorld();
    if (!r)
        return r;
    r = initPipeline();
    if (!r)
        return r;

    if (!m_config.headless()) {
        // Baseline for the resize check: the first frame must not look like a resize.
        m_window->framebufferSize(m_lastFramebufferWidth, m_lastFramebufferHeight);
    }

    m_wallStart = std::chrono::steady_clock::now();
    LOG_INFO("Application initialized successfully");
    return {};
}

void Application::shutdown() {
    // main() calls shutdown() explicitly and the destructor calls it again:
    // the second pass must stay silent (and must not touch released handles).
    if (m_shutdownDone)
        return;
    m_shutdownDone = true;

    if (m_vulkan && m_vulkan->device()) {
        vkDeviceWaitIdle(m_vulkan->device());

        if (m_visibilityPipeline)
            vkDestroyPipeline(m_vulkan->device(), m_visibilityPipeline, nullptr);
        if (m_shadePipeline)
            vkDestroyPipeline(m_vulkan->device(), m_shadePipeline, nullptr);
        if (m_computeLayout)
            vkDestroyPipelineLayout(m_vulkan->device(), m_computeLayout, nullptr);
        if (m_descLayout)
            vkDestroyDescriptorSetLayout(m_vulkan->device(), m_descLayout, nullptr);
    }
    m_visibilityPipeline = VK_NULL_HANDLE;
    m_shadePipeline = VK_NULL_HANDLE;
    m_computeLayout = VK_NULL_HANDLE;
    m_descLayout = VK_NULL_HANDLE;
    m_descriptorSets = {};
    // Buffers go before the VMA allocator, which dies with m_vulkan.reset():
    // their destructors have to call vmaDestroyBuffer while it still exists.
    m_frameConstantsData = {};
    for (auto &constants : m_frameConstants) {
        constants.reset();
    }
    m_worldHeaders.reset();
    m_worldOccupancy.reset();
    m_worldPool.reset();
    m_worldTopGrid.reset();
    m_world.reset();
    for (SlotImages &images : m_slotImages) {
        images = SlotImages{};
    }
    m_readback.reset();
    m_registry.reset();
    m_slang.reset();
    m_descriptors.reset();
    m_vulkan.reset();
    m_window.reset();

    LOG_INFO("Application shut down");
}

// ── Init sub-steps ────────────────────────────────────────────────────

Result<void> Application::initWindow() {
    m_window = std::make_unique<Window>();
    Window::setErrorCallback();
    return m_window->init(m_config.width, m_config.height, "Turi - Ara Engine");
}

Result<void> Application::initVulkan() {
    m_vulkan = std::make_unique<VulkanContext>();
    // A headless run passes no window: no surface, no swapchain, no GLFW.
    const Window *window = m_config.headless() ? nullptr : m_window.get();
    return m_vulkan->init(window, m_config.enableValidation);
}

Result<void> Application::initSlang() {
    m_slang = std::make_unique<SlangCompiler>();
    return m_slang->init();
}

Result<void> Application::initOutputImage() {
    // One output image per frame slot: the extent is the same for all of them.
    // Windowed: follow the swapchain (it may have been clamped to the surface).
    // Headless: the requested frame size, since there is no swapchain at all.
    u32 width = m_config.width;
    u32 height = m_config.height;
    if (!m_config.headless()) {
        const VkExtent2D extent = m_vulkan->swapchainExtent();
        width = extent.width;
        height = extent.height;
    }

    for (SlotImages &images : m_slotImages) {
        images.output = std::make_unique<Texture>();
        auto r = images.output->create(
            m_vulkan->vmaAllocator(), width, height, VK_FORMAT_R16G16B16A16_SFLOAT,
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, "Output Storage Image");
        if (!r) {
            return r;
        }
    }
    return {};
}

Result<void> Application::initGbuffers() { return createGbufferTextures(); }

Result<void> Application::createGbufferTextures() {
    // One G-buffer per frame slot, same extent as that slot's output image
    // (all slots share the extent): storage + readback. Layout: depth and
    // distance are R32F, normal packs n*0.5+0.5 into the RGB 10-bit fields with
    // the dominant axis in the 2-bit alpha, material is the 16-bit voxel id.
    const VkExtent2D extent = m_slotImages[0].output->extent();
    const VkImageUsageFlags usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;

    for (SlotImages &images : m_slotImages) {
        images.gDepth = std::make_unique<Texture>();
        images.gDistance = std::make_unique<Texture>();
        images.gNormal = std::make_unique<Texture>();
        images.gMaterial = std::make_unique<Texture>();

        auto r = images.gDepth->create(m_vulkan->vmaAllocator(), extent.width, extent.height,
                                       VK_FORMAT_R32_SFLOAT, usage, "G-buffer depth");
        if (!r)
            return r;
        r = images.gDistance->create(m_vulkan->vmaAllocator(), extent.width, extent.height,
                                     VK_FORMAT_R32_SFLOAT, usage, "G-buffer distance");
        if (!r)
            return r;
        r = images.gNormal->create(m_vulkan->vmaAllocator(), extent.width, extent.height,
                                   VK_FORMAT_A2B10G10R10_UNORM_PACK32, usage, "G-buffer normal");
        if (!r)
            return r;
        r = images.gMaterial->create(m_vulkan->vmaAllocator(), extent.width, extent.height,
                                     VK_FORMAT_R16_UINT, usage, "G-buffer material");
        if (!r)
            return r;
    }
    return {};
}

Result<void> Application::initWorld() {
    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(m_vulkan->physicalDevice(), &properties);

    // 256 MiB of resident bricks (pool + occupancy + headers at 1104 B each),
    // clamped by the largest range a single storage buffer may describe.
    std::size_t budget = std::size_t{256} << 20;
    if (budget > properties.limits.maxStorageBufferRange) {
        LOG_WARN("maxStorageBufferRange is %u bytes; shrinking the world budget",
                 properties.limits.maxStorageBufferRange);
        budget = properties.limits.maxStorageBufferRange;
    }

    // Effective radius: the half-open generator cannot exceed the 128-wide ring
    // without aliasing, so anything larger is clamped and the effective value is
    // what state.get reports.
    if (m_config.worldRadiusBricks > ara::kMaxTerrainRadiusBricks) {
        LOG_WARN("world radius %d exceeds %d bricks (the top grid ring); clamping",
                 m_config.worldRadiusBricks, ara::kMaxTerrainRadiusBricks);
        m_config.worldRadiusBricks = ara::kMaxTerrainRadiusBricks;
    }
    if (m_config.worldRadiusBricks < 0) {
        LOG_WARN("world radius %d is negative; clamping to 0", m_config.worldRadiusBricks);
        m_config.worldRadiusBricks = 0;
    }

    m_world = std::make_unique<ara::BrickMap>(ara::BrickMap::bricksForBudget(budget));
    const ara::TerrainParams terrainParams{m_config.worldSeed, m_config.worldRadiusBricks};
    auto generated = ara::generateTerrain(*m_world, terrainParams);
    if (!generated) {
        if (generated.error() == ErrorCode::WorldDoesNotFit) {
            // Fail the boot instead of keeping a world the budget truncated (D11).
            LOG_ERROR("World radius %d needs %zu pages but the budget holds %zu "
                      "(capacity_pages); reduce --world-radius",
                      m_config.worldRadiusBricks, ara::terrainPages(terrainParams),
                      m_world->capacityPages());
        } else {
            LOG_ERROR("World generation failed: %s", errorString(generated.error()));
        }
        return std::unexpected(generated.error());
    }
    m_worldBounds = *generated;

    LOG_INFO("World: seed %u, radius %d bricks, %zu/%zu bricks resident, bounds [%d..%d]x[%d..%d]x"
             "[%d..%d]",
             m_config.worldSeed, m_config.worldRadiusBricks, m_world->allocatedCount(),
             m_world->capacity(), m_worldBounds.minBrick.x, m_worldBounds.maxBrick.x,
             m_worldBounds.minBrick.y, m_worldBounds.maxBrick.y, m_worldBounds.minBrick.z,
             m_worldBounds.maxBrick.z);

    auto r = uploadWorldBuffer(m_worldTopGrid, m_world->topGridData().data(),
                               m_world->topGridData().size_bytes(), "world top grid");
    if (!r)
        return r;
    r = uploadWorldBuffer(m_worldPool, m_world->poolData().data(), m_world->poolData().size_bytes(),
                          "world pool");
    if (!r)
        return r;
    r = uploadWorldBuffer(m_worldOccupancy, m_world->occupancyData().data(),
                          m_world->occupancyData().size_bytes(), "world occupancy");
    if (!r)
        return r;
    r = uploadWorldBuffer(m_worldHeaders, m_world->headerData().data(),
                          m_world->headerData().size_bytes(), "world headers");
    if (!r)
        return r;

    // One host-visible, persistently mapped UBO per frame in flight.
    for (u32 slot = 0; slot < kFrameSlots; ++slot) {
        m_frameConstants[slot] = std::make_unique<Buffer>();
        auto created = m_frameConstants[slot]->create(
            m_vulkan->vmaAllocator(), sizeof(FrameConstants), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
            VMA_MEMORY_USAGE_AUTO,
            VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                VMA_ALLOCATION_CREATE_MAPPED_BIT,
            "frame constants");
        if (!created)
            return created;
        m_frameConstantsData[slot] = static_cast<FrameConstants *>(m_frameConstants[slot]->map());
        if (m_frameConstantsData[slot] == nullptr) {
            LOG_ERROR("Could not map the frame constants buffer (slot %u)", slot);
            return std::unexpected(ErrorCode::VulkanInitFailed);
        }
    }
    return {};
}

Result<void> Application::uploadWorldBuffer(std::unique_ptr<Buffer> &destination, const void *data,
                                            std::size_t bytes, const char *name) {
    if (bytes == 0 || data == nullptr) {
        LOG_ERROR("Refusing to upload an empty buffer (%s)", name);
        return std::unexpected(ErrorCode::InvalidArgument);
    }

    VmaAllocator allocator = m_vulkan->vmaAllocator();
    const auto size = static_cast<VkDeviceSize>(bytes);

    destination = std::make_unique<Buffer>();
    auto created = destination->create(
        allocator, size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO, 0, name);
    if (!created)
        return created;

    // Staging buffer for the one copy; it is destroyed as soon as the submit
    // has been fenced, so the peak host-visible cost is one world buffer at a time.
    Buffer staging;
    auto staged =
        staging.create(allocator, size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VMA_MEMORY_USAGE_AUTO,
                       VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT, "world staging");
    if (!staged)
        return staged;
    void *mapped = staging.map();
    if (mapped == nullptr) {
        LOG_ERROR("Could not map the staging buffer for %s", name);
        return std::unexpected(ErrorCode::OutOfGPUMemory);
    }
    std::memcpy(mapped, data, bytes);
    staging.flush(0, size);

    auto submitted = m_vulkan->submitOneShot([&](VkCommandBuffer cmd) {
        VkBufferCopy copy{};
        copy.size = size;
        vkCmdCopyBuffer(cmd, staging.buffer(), destination->buffer(), 1, &copy);
    });
    staging.destroy();
    if (!submitted) {
        LOG_ERROR("Uploading %s to the GPU failed: %s", name, errorString(submitted.error()));
    }
    return submitted;
}

Result<void> Application::initPipeline() {
    VkDevice device = m_vulkan->device();

    // Load pre-compiled SPIR-V (built by slangc at CMake time; path baked in
    // at configure time so the app runs from any working directory)
    const auto loadShader = [](const char *name, std::vector<u32> &out) {
        const std::filesystem::path path = std::filesystem::path(ARA_SHADER_DIR) / name;
        out = SlangCompiler::loadSpirvFromFile(path.string());
        return !out.empty();
    };

    std::vector<u32> visibilitySpv;
    if (!loadShader("visibility.spv", visibilitySpv)) {
        LOG_ERROR("Failed to load visibility.spv");
        return std::unexpected(ErrorCode::ShaderNotFound);
    }
    std::vector<u32> shadeSpv;
    if (!loadShader("shade.spv", shadeSpv)) {
        LOG_ERROR("Failed to load shade.spv");
        return std::unexpected(ErrorCode::ShaderNotFound);
    }

    // Descriptor set layout
    m_descriptors = std::make_unique<DescriptorManager>();
    m_descriptors->init(device);
    m_descLayout = m_descriptors->createComputeLayout();

    // Push constant range: float4 clearColor
    VkPushConstantRange pushRange{};
    pushRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pushRange.offset = 0;
    pushRange.size = 4 * sizeof(float);

    // Pipeline layout: 1 descriptor set + push constants
    VkPipelineLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layoutInfo.setLayoutCount = 1;
    layoutInfo.pSetLayouts = &m_descLayout;
    layoutInfo.pushConstantRangeCount = 1;
    layoutInfo.pPushConstantRanges = &pushRange;
    VK_CHECK(vkCreatePipelineLayout(device, &layoutInfo, nullptr, &m_computeLayout));

    // Two compute pipelines share the layout: visibility fills the G-buffer,
    // shade turns it into the output image.
    auto visibilityResult = m_slang->createComputePipeline(device, visibilitySpv, m_computeLayout);
    if (!visibilityResult)
        return std::unexpected(visibilityResult.error());
    m_visibilityPipeline = *visibilityResult;

    auto shadeResult = m_slang->createComputePipeline(device, shadeSpv, m_computeLayout);
    if (!shadeResult)
        return std::unexpected(shadeResult.error());
    m_shadePipeline = *shadeResult;

    // One descriptor set per frame slot, each pointing at its own UBO.
    for (u32 slot = 0; slot < kFrameSlots; ++slot) {
        m_descriptorSets[slot] = m_descriptors->allocateSet(m_descLayout, computeBindings(slot));
    }

    LOG_INFO("Visibility + shade compute pipelines initialized");
    return {};
}

// ── Main loop ─────────────────────────────────────────────────────────

Result<void> Application::run() {
    switch (m_config.mode) {
    case RunMode::Windowed:
        return runWindowed();
    case RunMode::Headless:
        return runHeadless();
    case RunMode::Mcp:
        return runMcp();
    }
    return std::unexpected(ErrorCode::InvalidArgument);
}

Result<void> Application::runWindowed() {
    Timer timer;

    while (!m_window->shouldClose() && ara::g_quitRequested == 0) {
        if (m_config.frames != 0 && m_frameCount >= m_config.frames) {
            break;
        }

        timer.start();
        m_window->pollEvents();

        // Window resized on the compositor side: rebuild the swapchain once per
        // size change, before acquiring, so beginFrame never deals with a stale
        // surface (the extent itself follows caps.currentExtent in VulkanContext).
        u32 fbWidth = 0;
        u32 fbHeight = 0;
        m_window->framebufferSize(fbWidth, fbHeight);
        if (fbWidth != m_lastFramebufferWidth || fbHeight != m_lastFramebufferHeight) {
            const VkExtent2D swapExtent = m_vulkan->swapchainExtent();
            LOG_INFO("Framebuffer resize: %ux%u -> %ux%u", swapExtent.width, swapExtent.height,
                     fbWidth, fbHeight);
            auto rebuilt = m_vulkan->recreateSwapchain(*m_window);
            if (!rebuilt) {
                LOG_ERROR("Swapchain rebuild failed on resize: %s", errorString(rebuilt.error()));
                return std::unexpected(rebuilt.error());
            }
            m_lastFramebufferWidth = fbWidth;
            m_lastFramebufferHeight = fbHeight;
        }

        updateFrame(timer.deltaTime());

        // beginFrame handles OUT_OF_DATE itself (recreate + retry, capped), so a
        // frame that started here always reaches endFrame. It only fails when the
        // swapchain cannot be rebuilt at all, or when a quit signal lands in the
        // middle of that retry path.
        u32 imageIndex = 0;
        auto begun = m_vulkan->beginFrame(imageIndex);
        if (!begun) {
            if (begun.error() == ErrorCode::QuitRequested) {
                LOG_INFO("Quit requested while waiting for a swapchain image");
                break;
            }
            LOG_ERROR("Frame start failed: %s", errorString(begun.error()));
            return std::unexpected(begun.error());
        }

        // The swapchain may have been rebuilt while acquiring (OUT_OF_DATE):
        // resize the storage images to the extent actually being presented.
        const VkExtent2D outExtent = outputExtent();
        const VkExtent2D newExtent = m_vulkan->swapchainExtent();
        if (outExtent.width != newExtent.width || outExtent.height != newExtent.height) {
            auto rebuildResult = rebuildOutputImage();
            if (!rebuildResult) {
                LOG_ERROR("Failed to recreate output image: %s",
                          errorString(rebuildResult.error()));
                return std::unexpected(rebuildResult.error());
            }
        }

        recordFrame(m_vulkan->currentCommandBuffer(), imageIndex);
        m_vulkan->endFrame(imageIndex);

        timer.stop();
        ++m_frameCount;

        if (!m_config.capturePath.empty() && m_config.captureFrameSet &&
            m_frameCount - 1 == m_config.captureFrame) {
            auto captureResult = captureOutputImage(m_config.capturePath);
            if (!captureResult) {
                return captureResult;
            }
        }
    }

    const f64 wallSeconds = wallTimeSeconds();
    LOG_INFO("Ran %llu frames in %.2fs simulated, %.2fs wall (avg %.3f ms/frame)",
             static_cast<unsigned long long>(m_frameCount), m_time, wallSeconds,
             wallSeconds * 1000.0 / static_cast<f64>(std::max<u64>(m_frameCount, 1)));

    // --capture without --capture-frame: the frame the loop stopped on.
    if (!m_config.capturePath.empty() && !m_captureDone) {
        if (m_frameCount == 0) {
            LOG_WARN("Nothing to capture: the run produced no frame");
        } else {
            if (m_config.captureFrameSet && m_frameCount - 1 < m_config.captureFrame) {
                LOG_WARN("Run ended before frame %llu; capturing the last frame rendered",
                         static_cast<unsigned long long>(m_config.captureFrame));
            }
            auto captureResult = captureOutputImage(m_config.capturePath);
            if (!captureResult) {
                return captureResult;
            }
        }
    }
    return {};
}

Result<void> Application::runHeadless() {
    if (m_config.frames == 0) {
        LOG_ERROR("A headless run needs a frame budget");
        return std::unexpected(ErrorCode::InvalidArgument);
    }

    const u64 captureAt = m_config.captureFrameSet ? m_config.captureFrame : (m_config.frames - 1);

    LOG_INFO("Headless run: %llu frames at %ux%u", static_cast<unsigned long long>(m_config.frames),
             m_config.width, m_config.height);

    while (ara::g_quitRequested == 0) {
        if (m_frameCount >= m_config.frames) {
            break;
        }

        const u64 frameIndex = m_frameCount;
        auto stepped = stepOffscreenFrame();
        if (!stepped) {
            return stepped;
        }

        if (!m_config.capturePath.empty() && frameIndex == captureAt) {
            auto captureResult = captureOutputImage(m_config.capturePath);
            if (!captureResult) {
                return captureResult;
            }
        }
    }

    const f64 wallSeconds = wallTimeSeconds();
    LOG_INFO("Ran %llu frames in %.2fs simulated, %.2fs wall (avg %.3f ms/frame)",
             static_cast<unsigned long long>(m_frameCount), m_time, wallSeconds,
             wallSeconds * 1000.0 / static_cast<f64>(std::max<u64>(m_frameCount, 1)));

    // A quit signal can end the run before the frame that was asked for; the
    // capture then takes the frame the loop stopped on, as the windowed loop does.
    if (!m_config.capturePath.empty() && !m_captureDone) {
        if (m_frameCount == 0) {
            LOG_WARN("Nothing to capture: the run produced no frame");
        } else {
            LOG_WARN("Run ended before frame %llu; capturing the last frame rendered",
                     static_cast<unsigned long long>(captureAt));
            auto captureResult = captureOutputImage(m_config.capturePath);
            if (!captureResult) {
                return captureResult;
            }
        }
    }
    return {};
}

Result<void> Application::stepOffscreenFrame() {
    // Fixed timestep: a headless/MCP run must be reproducible, otherwise the
    // capture of frame N would differ between runs (the clear colour animates
    // with time).
    constexpr f64 kHeadlessDelta = 1.0 / 60.0;

    updateFrame(kHeadlessDelta);

    const u32 slot = m_vulkan->currentFrame() % kFrameSlots;
    auto begun = m_vulkan->beginOffscreenFrame();
    if (!begun) {
        return begun;
    }
    recordCompute(m_vulkan->currentCommandBuffer(), slot);
    auto ended = m_vulkan->endOffscreenFrame();
    if (!ended) {
        return ended;
    }
    ++m_frameCount;
    return {};
}

Result<void> Application::rebuildOutputImage() {
    // Called between acquire and record: the device must be idle so the old
    // images and their descriptor sets can be released safely.
    vkDeviceWaitIdle(m_vulkan->device());

    for (SlotImages &images : m_slotImages) {
        images = SlotImages{};
    }
    auto result = initOutputImage();
    if (!result)
        return result;

    // The G-buffers follow the same extent as the output images.
    result = initGbuffers();
    if (!result)
        return result;

    m_descriptors->resetPool();
    for (u32 slot = 0; slot < kFrameSlots; ++slot) {
        m_descriptorSets[slot] = m_descriptors->allocateSet(m_descLayout, computeBindings(slot));
    }
    return {};
}

void Application::updateFrame(f64 dt) { m_time += dt; }

// ── Frame recording ───────────────────────────────────────────────────

void Application::recordCompute(VkCommandBuffer cmd, u32 slot) {
    SlotImages &images = m_slotImages[slot];
    // Dispatch by the slot's OUTPUT image: in a headless run there is no
    // swapchain to take a size from, and a windowed run keeps the extents in
    // sync. Every image this frame touches belongs to its own slot.
    const VkExtent2D extent = images.output->extent();
    const u32 groupsX = (extent.width + 15) / 16;
    const u32 groupsY = (extent.height + 15) / 16;

    // ── 1. Transition output + G-buffer: UNDEFINED → GENERAL (compute write).
    // The G-buffers are rewritten from scratch every frame, so discarding the
    // previous contents is exactly right; the images are per slot, so no other
    // in-flight frame shares them.
    transitionLayout(cmd, images.output->image(), VK_IMAGE_LAYOUT_UNDEFINED,
                     VK_IMAGE_LAYOUT_GENERAL);
    transitionLayout(cmd, images.gDepth->image(), VK_IMAGE_LAYOUT_UNDEFINED,
                     VK_IMAGE_LAYOUT_GENERAL);
    transitionLayout(cmd, images.gDistance->image(), VK_IMAGE_LAYOUT_UNDEFINED,
                     VK_IMAGE_LAYOUT_GENERAL);
    transitionLayout(cmd, images.gNormal->image(), VK_IMAGE_LAYOUT_UNDEFINED,
                     VK_IMAGE_LAYOUT_GENERAL);
    transitionLayout(cmd, images.gMaterial->image(), VK_IMAGE_LAYOUT_UNDEFINED,
                     VK_IMAGE_LAYOUT_GENERAL);

    const VkDescriptorSet set = m_descriptorSets[slot];

    // Animated clear colour (the shade pass paints its own sky; the constant is
    // kept for the debug clear shader and the pipeline contract).
    float t = static_cast<float>(m_time);
    float clearColor[4] = {
        0.5f + 0.5f * std::sin(t * 0.7f),
        0.3f + 0.3f * std::sin(t * 1.3f + 1.0f),
        0.6f + 0.4f * std::sin(t * 0.9f + 2.0f),
        1.0f,
    };
    writeFrameConstants(slot, clearColor);

    const auto bindAndDispatch = [&](VkPipeline pipeline) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_computeLayout, 0, 1, &set, 0,
                                nullptr);
        vkCmdPushConstants(cmd, m_computeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(clearColor),
                           clearColor);
        vkCmdDispatch(cmd, groupsX, groupsY, 1);
    };

    // ── 2. Visibility pass: one ray per pixel into the G-buffer ──────────
    bindAndDispatch(m_visibilityPipeline);

    // ── 3. Barrier: G-buffer writes visible to the shade pass ───────────
    VkImageMemoryBarrier gbufferBarriers[4]{};
    const VkImage gbufferImages[4] = {images.gDepth->image(), images.gDistance->image(),
                                      images.gNormal->image(), images.gMaterial->image()};
    for (u32 i = 0; i < 4; ++i) {
        VkImageMemoryBarrier &barrier = gbufferBarriers[i];
        barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        barrier.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        barrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        barrier.image = gbufferImages[i];
        barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    }
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 4,
                         gbufferBarriers);

    // ── 4. Shade pass: G-buffer → output image (linear RGBA16F) ─────────
    bindAndDispatch(m_shadePipeline);

    // ── 5. Barrier: output + G-buffer visible to a transfer read ────────
    VkImageMemoryBarrier readbackBarriers[5]{};
    readbackBarriers[0].image = images.output->image();
    for (u32 i = 0; i < 4; ++i) {
        readbackBarriers[i + 1].image = gbufferImages[i];
    }
    for (VkImageMemoryBarrier &barrier : readbackBarriers) {
        barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        barrier.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    }
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 0, nullptr, 0, nullptr, 5, readbackBarriers);
}

void Application::recordFrame(VkCommandBuffer cmd, u32 swapchainImageIndex) {
    // Compute into this frame's slot output image, then blit that into the
    // swapchain image. After this call the slot output sits in
    // TRANSFER_SRC_OPTIMAL, which is exactly the layout the capture path reads
    // it from.
    const u32 slot = m_vulkan->currentFrame() % kFrameSlots;
    SlotImages &images = m_slotImages[slot];
    recordCompute(cmd, slot);

    const VkExtent2D srcExtent = images.output->extent();
    const VkExtent2D dstExtent = m_vulkan->swapchainExtent();
    VkImage scImage = m_vulkan->swapchainImage(swapchainImageIndex);

    // ── 4. Transition swapchain: UNDEFINED → TRANSFER_DST ───────────
    transitionLayout(cmd, scImage, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);

    // ── 5. Blit output → swapchain ──────────────────────────────────
    VkImageBlit blit{};
    blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    blit.srcOffsets[0] = {0, 0, 0};
    blit.srcOffsets[1] = {static_cast<i32>(srcExtent.width), static_cast<i32>(srcExtent.height), 1};
    blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    blit.dstOffsets[0] = {0, 0, 0};
    blit.dstOffsets[1] = {static_cast<i32>(dstExtent.width), static_cast<i32>(dstExtent.height), 1};

    vkCmdBlitImage(cmd, images.output->image(), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, scImage,
                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_NEAREST);

    // ── 6. Transition swapchain: TRANSFER_DST → PRESENT_SRC ─────────
    transitionLayout(cmd, scImage, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                     VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
}

// ── Frame capture ─────────────────────────────────────────────────────

Result<void> Application::captureOutputImage(const std::string &path) {
    if (path.empty()) {
        return std::unexpected(ErrorCode::InvalidArgument);
    }

    // The image was written by the frame that just ended: wait for its fence
    // (no vkDeviceWaitIdle anywhere on this path).
    auto waited = m_vulkan->waitForFrameCompletion();
    if (!waited) {
        return waited;
    }

    if (!m_readback) {
        m_readback = std::make_unique<ImageReadback>();
        auto readbackInit = m_readback->init(*m_vulkan);
        if (!readbackInit) {
            return readbackInit;
        }
    }

    // The last submitted frame wrote the images of its own slot.
    const u32 slot = m_vulkan->lastSubmittedFrame() % kFrameSlots;
    const SlotImages &images = m_slotImages[slot];
    const VkExtent2D extent = images.output->extent();
    constexpr u32 kBytesPerPixel = 8; // R16G16B16A16_SFLOAT

    auto pixels = m_readback->read(images.output->image(), extent, kBytesPerPixel);
    if (!pixels) {
        return std::unexpected(pixels.error());
    }

    auto written =
        ara::writePngFromRGBA16F(path.c_str(), pixels->data(), extent.width, extent.height);
    if (!written) {
        return written;
    }

    m_captureDone = true;
    return {};
}

// ── Read-only state ───────────────────────────────────────────────────

void Application::setCamera(const Vec3 &position, f32 yawDegrees, f32 pitchDegrees) {
    m_camera.position = position;
    m_camera.yaw = yawDegrees;
    // Straight up/down would make the view basis degenerate (lookAt's up vector
    // is +Y), so the pitch stops just short of the poles.
    m_camera.pitch = std::clamp(pitchDegrees, -89.0f, 89.0f);
}

std::size_t Application::worldBricksAllocated() const {
    return m_world ? m_world->allocatedCount() : 0;
}

std::size_t Application::worldBrickCapacity() const { return m_world ? m_world->capacity() : 0; }

std::size_t Application::worldCapacityPages() const {
    return m_world ? m_world->capacityPages() : 0;
}

std::size_t Application::worldPagesResident() const {
    return m_world ? m_world->pagesResident() : 0;
}

u64 Application::worldHash() const { return m_world ? m_world->worldHash() : 0; }

ara::RaycastHit Application::raycast(const Vec3 &origin, const Vec3 &direction,
                                     f32 maxDistance) const {
    if (!m_world) {
        return {};
    }
    return ara::raycastWorld(*m_world, m_worldBounds, origin, direction, maxDistance);
}

VkExtent2D Application::gbufferExtent() const {
    const SlotImages &images = m_slotImages[0];
    if (!images.gDepth) {
        return {0, 0};
    }
    return images.gDepth->extent();
}

Result<GBufferSample> Application::sampleGbuffer(u32 x, u32 y) {
    // Read the G-buffer of the frame that ended last: its writer slot is the
    // only one whose images are final (the other may be in flight).
    const SlotImages &images = m_slotImages[m_vulkan->lastSubmittedFrame() % kFrameSlots];
    if (!images.gDepth || !images.gDistance || !images.gNormal || !images.gMaterial) {
        return std::unexpected(ErrorCode::InvalidArgument);
    }
    const VkExtent2D extent = images.gDepth->extent();
    if (x >= extent.width || y >= extent.height) {
        return std::unexpected(ErrorCode::InvalidArgument);
    }
    if (m_frameCount == 0) {
        return std::unexpected(ErrorCode::InvalidArgument);
    }

    auto waited = m_vulkan->waitForFrameCompletion();
    if (!waited) {
        return std::unexpected(waited.error());
    }
    if (!m_readback) {
        m_readback = std::make_unique<ImageReadback>();
        auto initialized = m_readback->init(*m_vulkan);
        if (!initialized) {
            return std::unexpected(initialized.error());
        }
    }

    const std::size_t texel = static_cast<std::size_t>(y) * extent.width + x;

    auto depthBytes = m_readback->read(images.gDepth->image(), extent, sizeof(f32));
    if (!depthBytes) {
        return std::unexpected(depthBytes.error());
    }
    auto distanceBytes = m_readback->read(images.gDistance->image(), extent, sizeof(f32));
    if (!distanceBytes) {
        return std::unexpected(distanceBytes.error());
    }
    auto normalBytes = m_readback->read(images.gNormal->image(), extent, sizeof(u32));
    if (!normalBytes) {
        return std::unexpected(normalBytes.error());
    }
    auto materialBytes = m_readback->read(images.gMaterial->image(), extent, sizeof(u16));
    if (!materialBytes) {
        return std::unexpected(materialBytes.error());
    }

    GBufferSample sample;
    u32 depthBits = 0;
    u32 distanceBits = 0;
    u32 packedNormal = 0;
    u16 material = 0;
    std::memcpy(&depthBits, depthBytes->data() + texel * sizeof(f32), sizeof(f32));
    std::memcpy(&distanceBits, distanceBytes->data() + texel * sizeof(f32), sizeof(f32));
    std::memcpy(&packedNormal, normalBytes->data() + texel * sizeof(u32), sizeof(u32));
    std::memcpy(&material, materialBytes->data() + texel * sizeof(u16), sizeof(u16));

    sample.depth = std::bit_cast<f32>(depthBits);
    sample.distance = std::bit_cast<f32>(distanceBits);
    sample.material = material;
    sample.hit = sample.distance >= 0.0f;

    const f32 r = static_cast<f32>(packedNormal & 0x3FFu) / 1023.0f * 2.0f - 1.0f;
    const f32 g = static_cast<f32>((packedNormal >> 10) & 0x3FFu) / 1023.0f * 2.0f - 1.0f;
    const f32 b = static_cast<f32>((packedNormal >> 20) & 0x3FFu) / 1023.0f * 2.0f - 1.0f;
    const u32 axis = (packedNormal >> 30) & 0x3u;
    sample.normal = Vec3{r, g, b};

    if (sample.hit) {
        if (axis == 0) {
            sample.face = static_cast<u8>(r > 0.0f ? 0 : 1);
        } else if (axis == 1) {
            sample.face = static_cast<u8>(g > 0.0f ? 2 : 3);
        } else {
            sample.face = static_cast<u8>(b > 0.0f ? 4 : 5);
        }
    }
    return sample;
}

ComputeBindings Application::computeBindings(u32 slot) const {
    // The descriptor set of a slot points at that slot's images only.
    const SlotImages &images = m_slotImages[slot];
    ComputeBindings bindings;
    bindings.outputImage = images.output->imageView();
    bindings.frameConstants = m_frameConstants[slot]->buffer();
    bindings.topGrid = m_worldTopGrid->buffer();
    bindings.pool = m_worldPool->buffer();
    bindings.occupancy = m_worldOccupancy->buffer();
    bindings.headers = m_worldHeaders->buffer();
    bindings.gDepth = images.gDepth->imageView();
    bindings.gDistance = images.gDistance->imageView();
    bindings.gNormal = images.gNormal->imageView();
    bindings.gMaterial = images.gMaterial->imageView();
    return bindings;
}

void Application::writeFrameConstants(u32 slot, const float clearColor[4]) {
    FrameConstants *constants = m_frameConstantsData[slot];
    if (constants == nullptr) {
        return;
    }

    const VkExtent2D extent = m_slotImages[slot].output->extent();
    const f32 aspect =
        extent.height > 0 ? static_cast<f32>(extent.width) / static_cast<f32>(extent.height) : 1.0f;

    FrameConstants values{};
    values.view = m_camera.view();
    values.proj = m_camera.proj(aspect);
    values.invViewProj = glm::inverse(values.proj * values.view);
    values.cameraPos = Vec4{m_camera.position, static_cast<f32>(m_time)};
    values.clearColor = Vec4{clearColor[0], clearColor[1], clearColor[2], clearColor[3]};
    values.worldMinBrick = IVec4{m_worldBounds.minBrick, 0};
    values.worldMaxBrick = IVec4{m_worldBounds.maxBrick, 0};

    std::memcpy(constants, &values, sizeof values);
    m_frameConstants[slot]->flush(0, sizeof values);
}

f64 Application::wallTimeSeconds() const {
    if (m_wallStart == std::chrono::steady_clock::time_point{}) {
        return 0.0;
    }
    return std::chrono::duration<f64>(std::chrono::steady_clock::now() - m_wallStart).count();
}

VkExtent2D Application::outputExtent() const {
    // Every slot shares the extent; slot 0 is the reference.
    if (!m_slotImages[0].output) {
        return {0, 0};
    }
    return m_slotImages[0].output->extent();
}

// ── Image layout transition helper ────────────────────────────────────

void Application::transitionLayout(VkCommandBuffer cmd, VkImage image, VkImageLayout oldLayout,
                                   VkImageLayout newLayout) {
    VkImageMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.oldLayout = oldLayout;
    barrier.newLayout = newLayout;
    barrier.image = image;
    barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

    // Determine access masks and pipeline stages from layouts
    VkPipelineStageFlags srcStage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
    VkPipelineStageFlags dstStage = VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;

    if (oldLayout == VK_IMAGE_LAYOUT_UNDEFINED && newLayout == VK_IMAGE_LAYOUT_GENERAL) {
        barrier.srcAccessMask = 0;
        barrier.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        srcStage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
        dstStage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    } else if (oldLayout == VK_IMAGE_LAYOUT_UNDEFINED &&
               newLayout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) {
        barrier.srcAccessMask = 0;
        barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        srcStage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
        dstStage = VK_PIPELINE_STAGE_TRANSFER_BIT;
    } else if (oldLayout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL &&
               newLayout == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR) {
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = 0;
        srcStage = VK_PIPELINE_STAGE_TRANSFER_BIT;
        dstStage = VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;
    }

    vkCmdPipelineBarrier(cmd, srcStage, dstStage, 0, 0, nullptr, 0, nullptr, 1, &barrier);
}
