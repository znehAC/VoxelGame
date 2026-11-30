// ara-engine: world::Edits implementation (CPU store, no GPU calls)

#include "world/Edits.h"

#include <algorithm>
#include <array>
#include <map>
#include <optional>
#include <set>

namespace ara {
namespace {

bool inEditRange(const VoxelEdit &edit) noexcept {
    const auto valid = [](i64 value) { return value >= -kMaxWorldCoord && value < kMaxWorldCoord; };
    return valid(edit.x) && valid(edit.y) && valid(edit.z);
}

struct TouchedBrick {
    BrickCoord64 coord{};
    BrickIndex index{kBrickEmpty};
};

// Pure, read-only traversal of the page ring and the pool free list. It mirrors
// what BrickMap::ensureBrickForWrite() does — alias-evict the page holding the
// ring cell, then take a free slot — so phase 3 (commit) cannot fail. Nothing
// here changes the store: no page is allocated, no page is evicted, no brick is
// reserved. That is what lets the journal block land before any mutation.
class ResidencyPlan {
  public:
    explicit ResidencyPlan(const BrickMap &world)
        : m_world(world), m_freeSlots(world.freePageCount()) {}

    // Whether the brick already exists (published/pending) or this plan will
    // reserve it. A brick whose page the plan evicts no longer exists.
    [[nodiscard]] bool exists(BrickCoord64 coord) const {
        for (const BrickCoord64 &reserved : m_reserved) {
            if (reserved == coord) {
                return true;
            }
        }
        const PageCoord page = brickToPage(coord);
        if (m_evicted.contains(page) || m_added.contains(page)) {
            return false;
        }
        // findBrickForWrite() resolves through the wrapped 128³ top grid, so a
        // brick of a *different* page aliasing this ring cell would read as
        // "already there". Trust the lookup only when the ring cell is held by
        // this page at commit time: otherwise ensureBrickForWrite() alias-evicts
        // the cell's page first (D8), so this brick does not exist yet and the
        // reservation must run the D11 content check.
        const std::optional<PageCoord> occupant = ringOccupant(BrickMap::ringCellIndex(page));
        if (!occupant.has_value() || !(*occupant == page)) {
            return false;
        }
        return m_world.findBrickForWrite(coord) != kBrickEmpty;
    }

    // Plan the reservation of `coord`'s brick. Returns an error when it cannot
    // fit: a full pool (OutOfMemory in edit, WorldDoesNotFit in generation) or,
    // during generation, an alias eviction of a page with revealed terrain (D11).
    Result<void> reserve(BrickCoord64 coord, EditOrigin origin) {
        const PageCoord page = brickToPage(coord);
        if (!resident(page)) {
            const std::size_t cell = BrickMap::ringCellIndex(page);
            const std::optional<PageCoord> occupant = ringOccupant(cell);
            if (occupant && !(*occupant == page)) {
                // ensureBrickForWrite evicts the aliasing page before it looks
                // for a free slot. Generation must never discard revealed
                // terrain (D11); an Origin::Edit eviction is normal (D8).
                if (origin == EditOrigin::Generation && hasContent(*occupant)) {
                    return std::unexpected(ErrorCode::WorldDoesNotFit);
                }
                evict(*occupant);
            }
            if (m_freeSlots == 0) {
                return std::unexpected(origin == EditOrigin::Generation ? ErrorCode::WorldDoesNotFit
                                                                        : ErrorCode::OutOfMemory);
            }
            --m_freeSlots;
            m_added.insert(page);
            m_evicted.erase(page); // re-allocated: the page is resident again
            m_ring[cell] = page;
        }
        m_reserved.push_back(coord);
        return {};
    }

  private:
    [[nodiscard]] bool resident(PageCoord page) const {
        if (m_added.contains(page)) {
            return true;
        }
        if (m_evicted.contains(page)) {
            return false;
        }
        return m_world.pageSlot(page) != kBrickEmpty;
    }

    [[nodiscard]] std::optional<PageCoord> ringOccupant(std::size_t cell) const {
        const auto it = m_ring.find(cell);
        if (it != m_ring.end()) {
            return it->second;
        }
        if (!m_world.ringCellOccupied(cell)) {
            return std::nullopt;
        }
        return m_world.ringCellPage(cell);
    }

    [[nodiscard]] bool hasContent(PageCoord page) const {
        if (m_added.contains(page)) {
            return false; // allocated by this plan: nothing is published yet
        }
        return m_world.pageHasPublishedContent(page);
    }

    // Mirror BrickMap::evictPage(): the page leaves residency, its slot returns
    // to the pool and its ring cell is cleared. A page the plan evicted and then
    // re-allocated is live again, so its second eviction must hand the slot back
    // instead of early-returning on the stale `m_evicted` entry.
    void evict(PageCoord page) {
        if (m_evicted.contains(page) && !m_added.contains(page)) {
            return;
        }
        m_added.erase(page);
        m_evicted.insert(page);
        ++m_freeSlots;
        m_ring[BrickMap::ringCellIndex(page)] = std::nullopt;
    }

    const BrickMap &m_world;
    std::size_t m_freeSlots;
    std::set<PageCoord> m_added;
    std::set<PageCoord> m_evicted;
    std::map<std::size_t, std::optional<PageCoord>> m_ring;
    std::vector<BrickCoord64> m_reserved;
};

} // namespace

namespace edit_detail {

Result<void> requireResolvedIndex(BrickIndex index) noexcept {
    if (index == kBrickEmpty) {
        return std::unexpected(ErrorCode::InvariantViolation);
    }
    return {};
}

} // namespace edit_detail

Edits::Edits(BrickMap &world, JournalSink *sink) : m_world(world), m_sink(sink) {}

Result<void> Edits::apply(std::span<const VoxelEdit> batch, EditOrigin origin) {
    m_dirtyPages.clear();
    if (batch.empty()) {
        return {};
    }

    // Validate the whole batch before touching the store: an out-of-range
    // coordinate rejects the batch with nothing changed and nothing journaled.
    for (const VoxelEdit &edit : batch) {
        if (!inEditRange(edit)) {
            return std::unexpected(ErrorCode::OutOfRange);
        }
    }
    if (origin == EditOrigin::Edit && m_sink == nullptr) {
        return std::unexpected(ErrorCode::InvalidArgument);
    }

    // Phase 1 — plan (pure). Walk the batch the way the commit will, but only
    // simulate residency: prove every brick can be reserved without allocating,
    // evicting or consuming a sequence number. This is the only fallible step,
    // and it runs before the journal block, so a sink failure can never lose a
    // page that the reservation phase evicted.
    ResidencyPlan plan(m_world);
    std::vector<BrickCoord64> seen;
    seen.reserve(batch.size() < 8 ? batch.size() : 8);
    for (const VoxelEdit &edit : batch) {
        const BrickCoord64 coord = worldToBrick64(edit.x, edit.y, edit.z);
        bool handled = false;
        for (const BrickCoord64 &candidate : seen) {
            if (candidate == coord) {
                handled = true;
                break;
            }
        }
        if (handled) {
            continue;
        }
        seen.push_back(coord);
        if (plan.exists(coord)) {
            continue;
        }
        if (auto reserved = plan.reserve(coord, origin); !reserved) {
            return reserved;
        }
    }

    // Phase 2 — write-ahead: the journal block lands (and is synced) before any
    // voxel changes and before any page is allocated or evicted. A failing sink
    // returns here with the store exactly as it was and consumes no sequence
    // number. A sink whose sync fails must not expose the block (see Journal.h).
    if (origin == EditOrigin::Edit) {
        std::vector<JournalRecord> records;
        records.reserve(batch.size());
        for (const VoxelEdit &edit : batch) {
            records.push_back(JournalRecord{edit.x, edit.y, edit.z, edit.voxel, m_nextSeq});
        }
        if (auto appended = m_sink->append(records); !appended) {
            return appended;
        }
        if (auto synced = m_sink->sync(); !synced) {
            return synced;
        }
    }

    // Phase 3 — commit: the plan proved it fits, so the reservations cannot fail
    // and the block written in phase 2 always describes a mutation that
    // happened. Touched bricks are published together, exactly like
    // revealPending(), so a brick never shows up half edited.
    //
    // Resolve every brick of the batch first: ensureBrickForWrite() may still
    // alias-evict a page, and an index derived before that eviction would point
    // into the memory the eviction handed to a different page. Only after all
    // pages/bricks are resolved and nothing else can be evicted or allocated do
    // the writes run, each against the page that owns its coordinate at commit.
    std::vector<TouchedBrick> touched;
    touched.reserve(4);
    for (const VoxelEdit &edit : batch) {
        const BrickCoord64 coord = worldToBrick64(edit.x, edit.y, edit.z);
        BrickIndex index = kBrickEmpty;
        for (const TouchedBrick &candidate : touched) {
            if (candidate.coord == coord) {
                index = candidate.index;
                break;
            }
        }
        if (index == kBrickEmpty) {
            index = m_world.ensureBrickForWrite(coord);
            if (auto resolved = edit_detail::requireResolvedIndex(index); !resolved) {
                return resolved;
            }
            touched.push_back(TouchedBrick{coord, index});
        }
    }

    for (const VoxelEdit &edit : batch) {
        const BrickCoord64 coord = worldToBrick64(edit.x, edit.y, edit.z);
        const PageCoord page = brickToPage(coord);
        if (m_world.pageSlot(page) == kBrickEmpty) {
            // The batch itself evicted this page through the ring alias (D8):
            // its coordinate is no longer in the store, so there is nothing to
            // write and the page is not dirty. The edit stays in the journal
            // and returns when the page is regenerated and the journal replayed.
            continue;
        }
        // The page is resident, so ensureBrickForWrite cannot evict anything
        // here: it either finds the brick resolved above or rebuilds the brick
        // of a page the batch re-allocated after a reset. Either way the write
        // lands on the page that owns the coordinate at commit time, never on
        // an index derived before an eviction.
        const BrickIndex index = m_world.ensureBrickForWrite(coord);
        if (auto resolved = edit_detail::requireResolvedIndex(index); !resolved) {
            return resolved;
        }
        const std::array<i32, 3> local{voxelLocalInBrick(edit.x), voxelLocalInBrick(edit.y),
                                       voxelLocalInBrick(edit.z)};
        m_world.writeLocal(index, IVec3{local[0], local[1], local[2]}, PackedVoxel{edit.voxel});
        m_dirtyPages.push_back(page);
    }

    // Publish only the bricks whose page is still resident: publishing a brick
    // of an evicted page would reveal an allocated-but-empty brick the batch
    // never wrote.
    for (const TouchedBrick &brick : touched) {
        if (m_world.pageSlot(brickToPage(brick.coord)) != kBrickEmpty) {
            m_world.publishBrick(brick.coord);
        }
    }

    std::sort(m_dirtyPages.begin(), m_dirtyPages.end());
    m_dirtyPages.erase(std::unique(m_dirtyPages.begin(), m_dirtyPages.end()), m_dirtyPages.end());
    if (origin == EditOrigin::Edit) {
        ++m_nextSeq;
    }
    return {};
}

} // namespace ara
