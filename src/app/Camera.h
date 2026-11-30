#pragma once
// ara-engine: the camera that frames the render
//
// Deliberately tiny: position plus two Euler angles, no input, no smoothing.
// An agent frames a shot with the MCP `camera.set` tool, so the same numbers
// always produce the same image — which is what the golden capture relies on.
//
// Angles follow a right-handed rotation about +Y: yaw 0 looks down -Z, +90°
// looks down -X (counter-clockwise seen from above). Pitch is a rotation about
// the camera's right axis, +90° straight up.

#include "core/Types.h"

#include <algorithm>
#include <cmath>

namespace ara {

struct Camera {
    static constexpr f32 kFovYDegrees = 60.0f;
    static constexpr f32 kNearPlane = 0.05f; // metres
    static constexpr f32 kFarPlane = 1000.0f;

    // Default = the golden camera: 3 m up, 8 m back from the origin, looking
    // down -Z and 10° down so the ground fills the lower half of the frame.
    Vec3 position{0.0f, 3.0f, 8.0f}; // metres
    f32 yaw = 0.0f;                  // degrees around +Y; 0 looks down -Z
    f32 pitch = -10.0f;              // degrees around +X; positive looks up

    [[nodiscard]] Vec3 forward() const {
        const f32 pitchRad = glm::radians(std::clamp(pitch, -89.0f, 89.0f));
        const f32 yawRad = glm::radians(yaw);
        // R_y(yaw) * R_x(pitch) * (0,0,-1): a right-handed rotation about +Y, so
        // +90° yaw turns the view from -Z to -X.
        return Vec3{-std::cos(pitchRad) * std::sin(yawRad), std::sin(pitchRad),
                    -std::cos(pitchRad) * std::cos(yawRad)};
    }

    [[nodiscard]] Mat4 view() const {
        return glm::lookAt(position, position + forward(), Vec3{0.0f, 1.0f, 0.0f});
    }

    // Right-handed projection with Vulkan's [0,1] depth range (not OpenGL's).
    [[nodiscard]] Mat4 proj(f32 aspect) const {
        return glm::perspectiveRH_ZO(glm::radians(kFovYDegrees), aspect > 0.0f ? aspect : 1.0f,
                                     kNearPlane, kFarPlane);
    }
};

} // namespace ara
