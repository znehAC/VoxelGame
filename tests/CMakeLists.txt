# ── CPU-side tests (no GPU, no window) ─────────────────────────────────

add_executable(ara-world-tests
    world_tests.cpp
)
target_link_libraries(ara-world-tests PRIVATE
    ara-world
    ara-flags
)

# One ctest case per check group: the binary takes the case name as its
# argument, so a red test names the invariant that broke.
set(ara_world_cases
    top-grid-index-positive
    top-grid-index-wraps-negative
    top-grid-index-wraps-overflow
    top-grid-index-negative-all-axes
    top-grid-index-bounds
    world-to-brick-and-local-roundtrip
    morton-range
    morton-inverse-roundtrip
    brick-bytes-account
    voxel-packing
    voxel-word-and-occupancy
    eviction-keeps-pool-until-reuse
    deferred-reveal
    pool-exhaustion
    top-grid-ring-aliases
    terrain-deterministic
    terrain-seed-differs
    terrain-radius-bounds
    allocate-pending-coord
    terrain-radius-halfopen
    terrain-bounds
    raycast-hits-terrain
    raycast-misses-sky
    raycast-bounds
)
foreach(case IN LISTS ara_world_cases)
    add_test(NAME "ara-world.${case}" COMMAND ara-world-tests "${case}")
endforeach()
