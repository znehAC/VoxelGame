// ara-engine: quit flag definition

#include "core/Signals.h"

namespace ara {

volatile std::sig_atomic_t g_quitRequested = 0;

} // namespace ara
