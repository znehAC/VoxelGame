#pragma once
// ara-engine: world::Edits — the single mutation point of the world store
//
// A batch of voxel edits in world-space i64 coordinates (ADR-0001 §4.1). The
// store maps them down to the 128³ ring internally; nothing outside src/world/
// learns about pages or the wrap.
//
// Two origins (D9):
//   Generation — the deterministic seed path; not journaled.
//   Edit       — a durable edit; the block is written to the injected sink
//                before the voxels change (write-ahead).
//
// An apply runs in three phases: reserve the bricks (the only fallible step),
// write the journal block (Origin::Edit only), then commit the voxels. A batch
// that fails in the first two phases leaves the store's voxel content and the
// journal untouched and does not consume a sequence number, so the sink never
// holds a record of an edit that did not happen and never repeats a seq. The
// whole batch is validated before any of that. Touched bricks are published
// together at the end, like revealPending(), so a brick never shows up half
// edited.
//
// An Origin::Edit alias eviction is a normal cache eviction (D8) and succeeds;
// only Origin::Generation fails with WorldDoesNotFit when a page of revealed
// terrain would be evicted (D11).

#include "core/Error.h"
#include "world/BrickMap.h"
#include "world/Journal.h"

#include <span>
#include <vector>

namespace ara {

struct VoxelEdit {
    i64 x{0};
    i64 y{0};
    i64 z{0};
    u16 voxel{0};
};

enum class EditOrigin {
    Generation,
    Edit,
};

class Edits {
  public:
    // `sink` may be nullptr for Generation only; Origin::Edit without a sink is
    // refused before any mutation.
    Edits(BrickMap &world, JournalSink *sink);

    Edits(const Edits &) = delete;
    Edits &operator=(const Edits &) = delete;

    Result<void> apply(std::span<const VoxelEdit> batch, EditOrigin origin);

    // Pages touched by the last non-empty apply, sorted by (x, y, z) and unique.
    [[nodiscard]] std::span<const PageCoord> dirtyPages() const { return m_dirtyPages; }

  private:
    BrickMap &m_world;
    JournalSink *m_sink;
    std::vector<PageCoord> m_dirtyPages;
    u64 m_nextSeq{1};
};

} // namespace ara
