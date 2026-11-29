// ara-engine: input manager implementation

#include "platform/InputManager.h"
#define GLFW_INCLUDE_VULKAN
#include <GLFW/glfw3.h>
#include <algorithm>

void InputManager::init(GLFWwindow* window) {
    m_window = window;
    m_keyState.fill(0);
    m_prevKeyState.fill(0);
    glfwGetCursorPos(window, &m_mouseX, &m_mouseY);
    m_prevMouseX = m_mouseX;
    m_prevMouseY = m_mouseY;
}

void InputManager::update() {
    m_prevKeyState = m_keyState;
    m_prevMouseX = m_mouseX;
    m_prevMouseY = m_mouseY;

    if (m_window) {
        glfwGetCursorPos(m_window, &m_mouseX, &m_mouseY);

        // Poll key states for keys we care about
        for (int key = GLFW_KEY_SPACE; key <= GLFW_KEY_LAST; ++key) {
            if (static_cast<u32>(key) < kMaxKeys) {
                m_keyState[static_cast<u32>(key)] =
                    (glfwGetKey(m_window, key) == GLFW_PRESS) ? u8(1) : u8(0);
            }
        }
        // Also cover the range before SPACE (printable chars, esc, etc.)
        for (int key = 0; key < GLFW_KEY_SPACE; ++key) {
            if (static_cast<u32>(key) < kMaxKeys) {
                m_keyState[static_cast<u32>(key)] =
                    (glfwGetKey(m_window, key) == GLFW_PRESS) ? u8(1) : u8(0);
            }
        }
    }
}

void InputManager::onKey(int key, int action) {
    if (static_cast<u32>(key) < kMaxKeys) {
        m_keyState[static_cast<u32>(key)] = (action != GLFW_RELEASE) ? u8(1) : u8(0);
    }
}

bool InputManager::keyDown(int key) const {
    return static_cast<u32>(key) < kMaxKeys && m_keyState[static_cast<u32>(key)] != 0;
}

bool InputManager::keyPressed(int key) const {
    return static_cast<u32>(key) < kMaxKeys
        && m_keyState[static_cast<u32>(key)] != 0
        && m_prevKeyState[static_cast<u32>(key)] == 0;
}

bool InputManager::keyReleased(int key) const {
    return static_cast<u32>(key) < kMaxKeys
        && m_keyState[static_cast<u32>(key)] == 0
        && m_prevKeyState[static_cast<u32>(key)] != 0;
}

void InputManager::mousePos(double& x, double& y) const {
    x = m_mouseX;
    y = m_mouseY;
}

void InputManager::mouseDelta(double& dx, double& dy) const {
    dx = m_mouseX - m_prevMouseX;
    dy = m_mouseY - m_prevMouseY;
}

bool InputManager::mouseButtonDown(int button) const {
    if (!m_window) return false;
    return glfwGetMouseButton(m_window, button) == GLFW_PRESS;
}
