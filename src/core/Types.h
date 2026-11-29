#pragma once
// ara-engine: mathematical types (host-side, via glm)

#include "Base.h"
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/constants.hpp>

// ── Host-side vector/matrix types ──────────────────────────────────────
using Vec3  = glm::vec3;
using Vec4  = glm::vec4;
using IVec3 = glm::ivec3;
using UVec3 = glm::uvec3;
using Mat4  = glm::mat4;

// ── Axis-aligned bounding box ──────────────────────────────────────────
struct AABB {
    Vec3 min{};
    Vec3 max{};
};

// ── Per-frame constants passed to GPU ──────────────────────────────────
struct alignas(16) FrameConstants {
    Mat4  view;
    Mat4  proj;
    Mat4  invViewProj;
    Vec4  cameraPos;     // .w = time in seconds
    Vec4  clearColor;    // Phase 1: what the compute shader fills
};
static_assert(sizeof(FrameConstants) <= 256, "FrameConstants must fit in push constants");
