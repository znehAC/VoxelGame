#pragma once
// ara-engine: mathematical types (host-side, via glm)

#include "Base.h"
#include <glm/glm.hpp>
#include <glm/gtc/constants.hpp>
#include <glm/gtc/matrix_transform.hpp>

// ── Host-side vector/matrix types ──────────────────────────────────────
using Vec3 = glm::vec3;
using Vec4 = glm::vec4;
using IVec3 = glm::ivec3;
using UVec3 = glm::uvec3;
using Mat4 = glm::mat4;

// ── Axis-aligned bounding box ──────────────────────────────────────────
struct AABB {
    Vec3 min{};
    Vec3 max{};
};

// ── Per-frame constants passed to GPU ──────────────────────────────────
// Set 0 binding 1 (uniform buffer). Layout matches `FrameConstants` in
// assets/shaders/terrain_probe.slang: three column-major matrices and two vec4s.
struct alignas(16) FrameConstants {
    Mat4 view;
    Mat4 proj;
    Mat4 invViewProj;
    Vec4 cameraPos;  // .xyz = eye in metres, .w = time in seconds
    Vec4 clearColor; // the animated clear colour, kept for the shaders that paint it
};
static_assert(sizeof(FrameConstants) == 224, "FrameConstants must match the shader struct");
