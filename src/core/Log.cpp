// ara-engine: logging implementation

#include "core/Log.h"

#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <ctime>

namespace {

// Optional file sink, opened from ARA_LOG_FILE or through logSetFile().
std::FILE *g_logFile = nullptr;
// Someone already chose the sink explicitly (logSetFile, e.g. --log-file):
// ARA_LOG_FILE must not steal it back on the first log line.
bool g_sinkChosen = false;

const char *levelTag(LogLevel level) {
    switch (level) {
    case LogLevel::Debug:
        return "DBG";
    case LogLevel::Info:
        return "INF";
    case LogLevel::Warn:
        return "WRN";
    case LogLevel::Error:
        return "ERR";
    }
    return "???";
}

// "YYYY-MM-DD HH:MM:SS.mmm", local time.
void formatTimestamp(char *buffer, std::size_t size) {
    const auto now = std::chrono::system_clock::now();
    const auto millis =
        std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()) %
        std::chrono::seconds(1);
    const std::time_t seconds = std::chrono::system_clock::to_time_t(now);

    std::tm local{};
    localtime_r(&seconds, &local);

    std::snprintf(buffer, size, "%04d-%02d-%02d %02d:%02d:%02d.%03d", local.tm_year + 1900,
                  local.tm_mon + 1, local.tm_mday, local.tm_hour, local.tm_min, local.tm_sec,
                  static_cast<int>(millis.count()));
}

// Opens the sink from the environment once, before the first line is written.
void openFileSinkFromEnv() {
    static const bool done = [] {
        if (!g_sinkChosen) {
            if (const char *path = std::getenv("ARA_LOG_FILE");
                path != nullptr && path[0] != '\0') {
                logSetFile(path);
            }
        }
        return true;
    }();
    (void)done;
}

} // namespace

void logSetFile(const char *path) {
    g_sinkChosen = true;

    if (g_logFile != nullptr) {
        std::fclose(g_logFile);
        g_logFile = nullptr;
    }
    if (path == nullptr || path[0] == '\0') {
        return;
    }

    g_logFile = std::fopen(path, "a");
    if (g_logFile == nullptr) {
        // Never fatal: keep logging to stderr and carry on.
        std::fprintf(stderr, "Warning: could not open log file '%s'; using stderr only\n", path);
    }
}

void logMessage(LogLevel level, const char *file, int line, const char *fmt, ...) {
    openFileSinkFromEnv();

    // Locate just the filename (not full path)
    const char *filename = file;
    if (const char *lastSlash = std::strrchr(file, '/'); lastSlash != nullptr) {
        filename = lastSlash + 1;
    }

    char timestamp[32];
    formatTimestamp(timestamp, sizeof(timestamp));

    char message[4096];
    std::va_list args;
    va_start(args, fmt);
    std::vsnprintf(message, sizeof(message), fmt, args);
    va_end(args);

    std::fprintf(stderr, "%s [%s] %s:%d] %s\n", timestamp, levelTag(level), filename, line,
                 message);

    if (g_logFile != nullptr) {
        std::fprintf(g_logFile, "%s [%s] %s:%d] %s\n", timestamp, levelTag(level), filename, line,
                     message);
        std::fflush(g_logFile);
    }
}
