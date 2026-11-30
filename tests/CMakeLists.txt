# ── CPU-side tests (no GPU, no window) ─────────────────────────────────

add_executable(ara-world-tests
    world_tests.cpp
)
target_link_libraries(ara-world-tests PRIVATE
    ara-world
    ara-flags
)

add_test(NAME ara-world COMMAND ara-world-tests)
