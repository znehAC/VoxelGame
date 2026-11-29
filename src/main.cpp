// ara-engine: entry point

#include "app/Application.h"
#include "core/Log.h"

int main() {
    Application app;

    auto result = app.init();
    if (!result) {
        LOG_ERROR("Failed to initialize: %s", errorString(result.error()));
        return 1;
    }

    app.run();
    app.shutdown();
    return 0;
}
