// ara-engine: command line parsing

#include "app/Cli.h"

#include "core/Log.h"
#include "world/Terrain.h"

#include <string_view>

namespace {

constexpr u64 kMaxFrames = 10'000'000;
constexpr u64 kMaxDimension = 16384;
// The half-open generator covers [-R, R); the top grid ring is 128 bricks wide,
// so R = 64 is exactly one ring and anything larger would alias onto itself.
// Larger inputs are accepted and clamped with a warning, not rejected.
constexpr u64 kMaxWorldRadius = static_cast<u64>(ara::kMaxTerrainRadiusBricks);

bool parseUnsigned(std::string_view text, u64 &out) {
    if (text.empty() || text.size() > 10) {
        return false;
    }
    u64 value = 0;
    for (const char c : text) {
        if (c < '0' || c > '9') {
            return false;
        }
        value = value * 10 + static_cast<u64>(c - '0');
    }
    out = value;
    return true;
}

} // namespace

CliParseResult parseCli(int argc, char **argv) {
    CliParseResult result;
    CliOptions &opt = result.options;

    auto fail = [&result](std::string message) {
        result.status = CliStatus::UsageError;
        result.error = std::move(message);
        return result;
    };

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        const bool hasValue = (i + 1) < argc;

        if (arg == "--help" || arg == "-h") {
            result.status = CliStatus::Help;
            return result;
        }
        if (arg == "--headless") {
            if (opt.mode == RunMode::Mcp) {
                return fail("--headless and --mcp are mutually exclusive");
            }
            opt.mode = RunMode::Headless;
            continue;
        }
        if (arg == "--mcp") {
            if (opt.mode == RunMode::Headless) {
                return fail("--headless and --mcp are mutually exclusive");
            }
            opt.mode = RunMode::Mcp;
            continue;
        }
        if (arg == "--no-validation") {
            opt.noValidation = true;
            continue;
        }
        if (arg == "--frames") {
            if (!hasValue) {
                return fail("--frames needs a value");
            }
            u64 value = 0;
            if (!parseUnsigned(argv[++i], value) || value == 0 || value > kMaxFrames) {
                return fail("--frames expects a frame count from 1 to 10000000");
            }
            opt.frames = value;
            opt.framesSet = true;
            continue;
        }
        if (arg == "--width" || arg == "--height") {
            if (!hasValue) {
                return fail(std::string(arg) + " needs a value");
            }
            u64 value = 0;
            if (!parseUnsigned(argv[++i], value) || value == 0 || value > kMaxDimension) {
                return fail(std::string(arg) + " expects a size from 1 to 16384");
            }
            if (arg == "--width") {
                opt.width = static_cast<u32>(value);
            } else {
                opt.height = static_cast<u32>(value);
            }
            continue;
        }
        if (arg == "--capture") {
            if (!hasValue) {
                return fail("--capture needs a path");
            }
            opt.capturePath = argv[++i];
            if (opt.capturePath.empty()) {
                return fail("--capture needs a path");
            }
            continue;
        }
        if (arg == "--capture-frame") {
            if (!hasValue) {
                return fail("--capture-frame needs a value");
            }
            u64 value = 0;
            if (!parseUnsigned(argv[++i], value) || value > kMaxFrames) {
                return fail("--capture-frame expects a frame index from 0 to 10000000");
            }
            opt.captureFrame = value;
            opt.captureFrameSet = true;
            continue;
        }
        if (arg == "--seed") {
            if (!hasValue) {
                return fail("--seed needs a value");
            }
            u64 value = 0;
            if (!parseUnsigned(argv[++i], value) || value > 0xFFFFFFFFull) {
                return fail("--seed expects an unsigned 32-bit value");
            }
            opt.worldSeed = static_cast<u32>(value);
            continue;
        }
        if (arg == "--world-radius") {
            if (!hasValue) {
                return fail("--world-radius needs a value");
            }
            u64 value = 0;
            if (!parseUnsigned(argv[++i], value) || value > 0xFFFFFFFFull) {
                return fail("--world-radius expects an unsigned 32-bit value");
            }
            if (value > kMaxWorldRadius) {
                LOG_WARN("--world-radius %llu exceeds the maximum %llu; clamping",
                         static_cast<unsigned long long>(value),
                         static_cast<unsigned long long>(kMaxWorldRadius));
                value = kMaxWorldRadius;
            }
            opt.worldRadiusBricks = static_cast<i32>(value);
            continue;
        }
        if (arg == "--log-file") {
            if (!hasValue) {
                return fail("--log-file needs a path");
            }
            opt.logFile = argv[++i];
            if (opt.logFile[0] == '\0') {
                return fail("--log-file needs a path");
            }
            continue;
        }

        if (!arg.empty() && arg.front() == '-') {
            return fail("unknown option '" + std::string(arg) + "'");
        }
        return fail("unexpected argument '" + std::string(arg) + "'");
    }

    // ── Cross-flag rules ────────────────────────────────────────────
    if (opt.mode == RunMode::Headless && !opt.framesSet) {
        return fail("--headless requires --frames N (a headless run has no window to close)");
    }
    if (opt.mode == RunMode::Mcp) {
        // The server owns the frame budget: a fixed run or a one-shot capture is
        // a CLI concern, and mixing them would make the loop ambiguous.
        if (opt.framesSet) {
            return fail("--mcp does not take --frames (drive frames with run.frames)");
        }
        if (!opt.capturePath.empty()) {
            return fail("--mcp does not take --capture (use the capture tool)");
        }
    }
    if (opt.captureFrameSet && opt.capturePath.empty()) {
        return fail("--capture-frame needs --capture");
    }
    if (opt.captureFrameSet && opt.framesSet && opt.captureFrame >= opt.frames) {
        return fail("--capture-frame must be less than --frames");
    }

    // ── Mode defaults ───────────────────────────────────────────────
    if (opt.mode != RunMode::Windowed) {
        if (opt.width == 0) {
            opt.width = 640;
        }
        if (opt.height == 0) {
            opt.height = 480;
        }
    } else {
        if (opt.width == 0) {
            opt.width = 1920;
        }
        if (opt.height == 0) {
            opt.height = 1080;
        }
    }

    return result;
}

void printUsage(std::FILE *out) {
    std::fputs("Usage: ara [options]\n"
               "\n"
               "  --headless             run without a window (requires --frames)\n"
               "  --mcp                  serve the MCP control surface on stdio (headless,\n"
               "                         single instance, no --frames/--capture)\n"
               "  --frames N             run N frames and exit (mandatory with --headless)\n"
               "  --width W              frame width  (window: 1920, headless: 640)\n"
               "  --height H             frame height (window: 1080, headless: 480)\n"
               "  --capture PATH.png     write the captured frame as a PNG\n"
               "  --capture-frame N      frame to capture, 0-based (default: the last one)\n"
               "  --seed N               world generation seed (default: 1)\n"
               "  --world-radius N       terrain radius in bricks, half-open [0,64] (default: 64)\n"
               "  --no-validation        disable the Vulkan validation layer\n"
               "  --log-file PATH        mirror the log into PATH (same as ARA_LOG_FILE)\n"
               "  -h, --help             show this help and exit\n"
               "\n"
               "MCP tools: state.get, camera.set, raycast, gbuffer.sample, run.frames,\n"
               "           capture, quit. JSON-RPC 2.0, one message per line on\n"
               "           stdin/stdout; the log stays on stderr.\n"
               "\n"
               "Exit codes: 0 success, 1 runtime failure, 2 usage error.\n",
               out);
}
