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
    page-allocates-contiguous
    page-cleared-on-allocation
    page-alias-evicts
    page-hash-slot-independent
    world-hash-capacity-independent
    world-hash-one-voxel
    journal-roundtrip
    journal-sink-failure-aborts
    edits-reject-out-of-range
    replay-matches-live
    replay-rejects-order
    world-hash-order-matters
    terrain-does-not-fit
    terrain-fits-without-evictions
    edit-evicts-without-error
    terrain-ring-alias-fails
    edits-out-of-memory-keeps-journal
    edit-alias-fails-journal-keeps-store
    journal-sync-failure-aborts
    edit-alias-succeeds-after-failed-edit
    edit-batch-alias-writes-to-owner
    edit-batch-two-pages-no-alias
    edit-generation-alias-refuses-content
    edit-batch-reuses-ring-cell-pages
    edit-runtime-guard-rejects-unresolved
)
foreach(case IN LISTS ara_world_cases)
    add_test(NAME "ara-world.${case}" COMMAND ara-world-tests "${case}")
endforeach()

# Card #51: the headless boot is silent under validation — measured as "no
# line containing VK[ (any level) or VUID on stderr". Runs the real binary, so
# any startup VUID or warning fails ctest instead of waiting for a human to read
# the log.
add_test(NAME "ara-app.headless-silent"
         COMMAND ${CMAKE_COMMAND} -DARA_BINARY=$<TARGET_FILE:ara>
                 -P ${CMAKE_CURRENT_SOURCE_DIR}/headless_silent.cmake)
