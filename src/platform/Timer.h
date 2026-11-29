#pragma once
// ara-engine: high-resolution frame timer

#include "core/Base.h"
#include <chrono>

class Timer {
public:
    void start();      // Call at beginning of frame
    void stop();       // Call at end of frame

    f64 deltaTime() const { return m_delta; }   // seconds
    f64 elapsedTime() const { return m_elapsed; } // total seconds since first start
    u64 frameCount() const { return m_frameCount; }

private:
    using Clock = std::chrono::high_resolution_clock;
    using TimePoint = Clock::time_point;

    TimePoint m_lastTime{};
    TimePoint m_startTime{};
    f64 m_delta = 0.0;
    f64 m_elapsed = 0.0;
    u64 m_frameCount = 0;
};
