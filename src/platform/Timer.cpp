// ara-engine: frame timer implementation

#include "platform/Timer.h"

void Timer::start() {
    auto now = Clock::now();
    if (m_frameCount == 0) {
        m_lastTime  = now;
        m_startTime = now;
    }
    std::chrono::duration<f64> diff = now - m_lastTime;
    m_delta = diff.count();
    m_lastTime = now;
}

void Timer::stop() {
    auto now = Clock::now();
    std::chrono::duration<f64> diff = now - m_startTime;
    m_elapsed = diff.count();
    ++m_frameCount;
}
