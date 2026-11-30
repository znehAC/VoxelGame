#pragma once
// ara-engine: process-wide quit flag shared between the signal handler and the
// frame loop (application and GPU layers both poll it).

#include <csignal>

namespace ara {

// Set to 1 by the SIGTERM/SIGINT handler installed in main(); the frame loop and
// any retry path inside it check it. Plain sig_atomic_t so the handler stays
// async-signal-safe.
extern volatile std::sig_atomic_t g_quitRequested;

} // namespace ara
