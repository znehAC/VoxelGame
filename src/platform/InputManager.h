#pragma once
// ara-engine: keyboard and mouse input state

#include "core/Base.h"

struct GLFWwindow;

class InputManager {
public:
    void init(GLFWwindow* window);
    void update();          // Call once per frame
    void onKey(int key, int action);

    // Keyboard queries
    bool keyDown(int key) const;
    bool keyPressed(int key) const;   // Edge: just pressed this frame
    bool keyReleased(int key) const;

    // Mouse
    void mousePos(double& x, double& y) const;
    void mouseDelta(double& dx, double& dy) const;
    bool mouseButtonDown(int button) const;

private:
    GLFWwindow* m_window = nullptr;

    // Simple fixed-size key state arrays
    static constexpr u32 kMaxKeys = 512;
    std::array<u8, kMaxKeys> m_keyState{};       // 0=up, 1=down
    std::array<u8, kMaxKeys> m_prevKeyState{};   // previous frame

    double m_mouseX = 0.0, m_mouseY = 0.0;
    double m_prevMouseX = 0.0, m_prevMouseY = 0.0;
};
