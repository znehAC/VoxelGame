// ara-engine: entry point

#include "app/Application.h"
#include "app/Cli.h"
#include "core/Log.h"
#include "core/Signals.h"

#include <csignal>
#include <cstdio>

namespace {

// Async-signal-safe by construction: only stores into a sig_atomic_t.
void handleTerminateSignal(int /*signal*/) { ara::g_quitRequested = 1; }

void installSignalHandlers() {
    struct sigaction action{};
    action.sa_handler = handleTerminateSignal;
    sigemptyset(&action.sa_mask);
    action.sa_flags = SA_RESTART; // keep blocked Vulkan calls from failing on EINTR
    sigaction(SIGTERM, &action, nullptr);
    sigaction(SIGINT, &action, nullptr);
}

ApplicationConfig configFromCli(const CliOptions &options) {
    ApplicationConfig config;
    config.headless = options.headless;
    config.enableValidation = !options.noValidation;
    config.width = options.width;
    config.height = options.height;
    config.frames = options.frames;
    config.capturePath = options.capturePath;
    config.captureFrameSet = options.captureFrameSet;
    config.captureFrame = options.captureFrame;
    return config;
}

} // namespace

int main(int argc, char **argv) {
    const CliParseResult cli = parseCli(argc, argv);
    if (cli.status == CliStatus::Help) {
        printUsage(stdout);
        return 0;
    }
    if (cli.status == CliStatus::UsageError) {
        std::fprintf(stderr, "ara: %s\n\n", cli.error.c_str());
        printUsage(stderr);
        return 2;
    }

    // Set the sink before the first log line, so the flag wins over ARA_LOG_FILE
    // (the log keeps the flag's file for the whole run).
    if (cli.options.logFile != nullptr) {
        logSetFile(cli.options.logFile);
    }

    installSignalHandlers();

    {
        Application app;

        auto result = app.init(configFromCli(cli.options));
        if (!result) {
            LOG_ERROR("Failed to initialize: %s", errorString(result.error()));
            return 1;
        }

        // Returns on the frame budget, window close, SIGTERM or SIGINT (exit 0);
        // fails only on an unrecoverable environment error.
        auto runResult = app.run();
        app.shutdown(); // explicit, and the destructor's second call is a no-op
        if (!runResult) {
            LOG_ERROR("Run aborted: %s", errorString(runResult.error()));
            return 1;
        }
    }
    return 0;
}
