// ara-engine: entry point

#include "app/Application.h"
#include "core/Log.h"
#include "core/Signals.h"

#include <csignal>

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

} // namespace

int main() {
    installSignalHandlers();

    {
        Application app;

        auto result = app.init();
        if (!result) {
            LOG_ERROR("Failed to initialize: %s", errorString(result.error()));
            return 1;
        }

        // Returns on window close, SIGTERM or SIGINT (exit 0); fails only when
        // the swapchain cannot be rebuilt, which is an environment error.
        auto runResult = app.run();
        app.shutdown(); // explicit, and the destructor's second call is a no-op
        if (!runResult) {
            LOG_ERROR("Run aborted: %s", errorString(runResult.error()));
            return 1;
        }
    }
    return 0;
}
