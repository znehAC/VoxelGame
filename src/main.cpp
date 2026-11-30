// ara-engine: entry point

#include "app/Application.h"
#include "app/Cli.h"
#include "core/Log.h"
#include "core/Signals.h"

#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/file.h>
#include <unistd.h>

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

    // A client that goes away (an --mcp client closing stdout, a pipe consumer
    // dying) must not kill the process with SIGPIPE (exit 141): ignore it, so
    // the write fails with EPIPE and the MCP loop reports it and exits 1
    // through the normal failure path.
    struct sigaction ignorePipe{};
    ignorePipe.sa_handler = SIG_IGN;
    sigemptyset(&ignorePipe.sa_mask);
    sigaction(SIGPIPE, &ignorePipe, nullptr);
}

// ── Single-instance lock (MCP mode only) ─────────────────────────────
// Two MCP servers on one GPU share VRAM, the log file and the capture path with
// no arbitration, so only one may run. $XDG_RUNTIME_DIR is empty in the agent
// shell on this machine, so both "unset" and "empty" fall back to /tmp.
class InstanceLock {
  public:
    ~InstanceLock() {
        if (m_fd >= 0) {
            ::close(m_fd);
        }
    }

    InstanceLock() = default;
    InstanceLock(const InstanceLock &) = delete;
    InstanceLock &operator=(const InstanceLock &) = delete;

    bool acquire(std::string &message) {
        const std::string path = lockPath();
        const int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600);
        if (fd < 0) {
            message = "could not open the instance lock " + path + ": " + std::strerror(errno);
            return false;
        }
        if (::flock(fd, LOCK_EX | LOCK_NB) != 0) {
            const int lockError = errno;
            ::close(fd);
            if (lockError == EWOULDBLOCK) {
                message = "another ara instance holds " + path + " (--mcp is single-instance)";
            } else {
                message = "could not lock " + path + ": " + std::strerror(lockError);
            }
            return false;
        }
        m_fd = fd;
        return true;
    }

  private:
    static std::string lockPath() {
        const char *runtimeDir = std::getenv("XDG_RUNTIME_DIR");
        if (runtimeDir != nullptr && runtimeDir[0] != '\0' &&
            ::access(runtimeDir, W_OK | X_OK) == 0) {
            return std::string(runtimeDir) + "/ara.lock";
        }
        return "/tmp/ara-" + std::to_string(::getuid()) + ".lock";
    }

    int m_fd = -1;
};

ApplicationConfig configFromCli(const CliOptions &options) {
    ApplicationConfig config;
    config.mode = options.mode;
    config.enableValidation = !options.noValidation;
    config.width = options.width;
    config.height = options.height;
    config.frames = options.frames;
    config.capturePath = options.capturePath;
    config.captureFrameSet = options.captureFrameSet;
    config.captureFrame = options.captureFrame;
    config.worldSeed = options.worldSeed;
    config.worldRadiusBricks = options.worldRadiusBricks;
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

    // MCP is a single-instance server: take the lock before the Vulkan device
    // exists, so the second process fails without touching the GPU.
    InstanceLock instanceLock;
    if (cli.options.mode == RunMode::Mcp) {
        std::string lockMessage;
        if (!instanceLock.acquire(lockMessage)) {
            std::fprintf(stderr, "ara: %s\n", lockMessage.c_str());
            return 1;
        }
    }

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
