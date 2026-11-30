#pragma once
// ara-engine: command line parsing for harness v1 (hand-written: the flag set
// is small and a parser dependency would cost more than it saves)

#include "core/Base.h"

#include <cstdio>
#include <string>

// What the process was asked to do, before any Vulkan object exists.
struct CliOptions {
    RunMode mode = RunMode::Windowed;
    bool noValidation = false;

    // Frame budget. 0 means "no limit", which only a window run may ask for.
    u64 frames = 0;
    bool framesSet = false;

    // 0 means "take the default for the mode" (windowed 1920x1080, headless 640x480).
    u32 width = 0;
    u32 height = 0;

    std::string capturePath; // empty = do not capture
    bool captureFrameSet = false;
    u64 captureFrame = 0; // index of the frame to capture (0-based)

    // World generation (card #43). Fixed defaults: same seed, same terrain.
    u32 worldSeed = 1;
    i32 worldRadiusBricks = 64;

    const char *logFile = nullptr; // nullptr = no --log-file flag
};

enum class CliStatus {
    Ok,
    Help,      // --help: print usage and exit 0
    UsageError // bad flags: print the message + usage and exit 2
};

struct CliParseResult {
    CliStatus status = CliStatus::Ok;
    CliOptions options;
    std::string error;
};

// Parses argv (argv[0] is the program name) and applies the mode defaults and
// the cross-flag rules (headless needs --frames, sizes must be > 0, ...).
CliParseResult parseCli(int argc, char **argv);

void printUsage(std::FILE *out);
