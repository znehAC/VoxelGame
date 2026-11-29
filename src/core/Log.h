#pragma once
// ara-engine: logging utilities

#include "Base.h"

enum class LogLevel : u8 {
    Debug = 0,
    Info  = 1,
    Warn  = 2,
    Error = 3,
};

void logMessage(LogLevel level, const char* file, int line, const char* fmt, ...);

#define LOG_DEBUG(fmt, ...) logMessage(LogLevel::Debug, __FILE__, __LINE__, fmt, ##__VA_ARGS__)
#define LOG_INFO(fmt, ...)  logMessage(LogLevel::Info,  __FILE__, __LINE__, fmt, ##__VA_ARGS__)
#define LOG_WARN(fmt, ...)  logMessage(LogLevel::Warn,  __FILE__, __LINE__, fmt, ##__VA_ARGS__)
#define LOG_ERROR(fmt, ...) logMessage(LogLevel::Error, __FILE__, __LINE__, fmt, ##__VA_ARGS__)
