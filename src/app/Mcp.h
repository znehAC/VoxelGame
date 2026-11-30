#pragma once
// ara-engine: MCP control surface (JSON-RPC 2.0 over stdio, one message per line)

#include "core/Base.h"
#include "core/Error.h"

class Application;

// Serves the v1 tool set (state.get, run.frames, capture, quit) on stdin/stdout.
//
// Single-threaded by design: the loop polls stdin with a short timeout and runs
// frames in this same thread, so no Vulkan object or Application state is ever
// shared across threads. In this mode stdout carries JSON-RPC frames only; the
// log stays on stderr / --log-file.
class McpServer {
  public:
    explicit McpServer(Application &app);

    // Returns on `quit`, on SIGTERM/SIGINT (poll wakes up every 200 ms) and on
    // stdin EOF. Fails only on a fatal runtime error (device lost, broken stdin).
    Result<void> serve();

  private:
    Application &m_app;
};
