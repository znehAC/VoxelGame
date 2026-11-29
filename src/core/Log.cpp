// ara-engine: logging implementation

#include "core/Log.h"
#include <cstdarg>
#include <ctime>

static const char *levelPrefix(LogLevel level) {
    switch (level) {
    case LogLevel::Debug:
        return "\033[90m[DBG]\033[0m";
    case LogLevel::Info:
        return "\033[36m[INF]\033[0m";
    case LogLevel::Warn:
        return "\033[33m[WRN]\033[0m";
    case LogLevel::Error:
        return "\033[31m[ERR]\033[0m";
    }
    return "???";
}

void logMessage(LogLevel level, const char *file, int line, const char *fmt, ...) {
    // Locate just the filename (not full path)
    const char *filename = file;
    if (const char *lastSlash = std::strrchr(file, '/'); lastSlash != nullptr) {
        filename = lastSlash + 1;
    }

    std::fprintf(stderr, "%s %s:%d] ", levelPrefix(level), filename, line);

    std::va_list args;
    va_start(args, fmt);
    std::vfprintf(stderr, fmt, args);
    va_end(args);

    std::fprintf(stderr, "\n");
}
