// ara-engine: world::Edits implementation (CPU store, no GPU calls)

#include "world/Edits.h"

#include <algorithm>
#include <array>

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

// Reservations made by an apply that is being abandoned: the pending bricks
// were never published, so dropping them restores the store's voxel content;
// the pages this apply made resident go back to the pool.
void dropReservations(BrickMap &world, std::span<const TouchedBrick> bricks,
                      std::span<const PageCoord> pages) {
    for (const TouchedBrick &brick : bricks) {
        world.releaseBrick(brick.coord);
    }
    for (const PageCoord &page : pages) {
        world.releasePage(page);
    }
}

} // namespace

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

    // Phase 1 — reserve every brick the batch touches. This is the only part of
    // the mutation that can run out of room, and it runs before the journal
    // block: a failure leaves no record for an edit that never happened and does
    // not consume a sequence number. A reservation is a pending brick, invisible
    // to readers, so dropping the reservations reverts the store's content.
    std::vector<TouchedBrick> touched;
    touched.reserve(4);
    std::vector<BrickIndex> targets; // the brick of each edit, in batch order
    targets.reserve(batch.size());
    std::vector<TouchedBrick> createdBricks;
    createdBricks.reserve(4);
    std::vector<PageCoord> createdPages;
    createdPages.reserve(4);
    const std::size_t evictionsBefore = m_world.contentEvictions();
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
            const bool brickExisted = m_world.findBrickForWrite(coord) != kBrickEmpty;
            const PageCoord page = brickToPage(coord);
            const bool pageExisted = m_world.pageSlot(page) != kBrickEmpty;
            index = m_world.ensureBrickForWrite(coord);
            if (index == kBrickEmpty) {
                // No page slot was left. During generation the world does not fit
                // the budget (D11); an edit cannot allocate a page (pool full).
                dropReservations(m_world, createdBricks, createdPages);
                return std::unexpected(origin == EditOrigin::Generation ? ErrorCode::WorldDoesNotFit
                                                                        : ErrorCode::OutOfMemory);
            }
            touched.push_back(TouchedBrick{coord, index});
            if (!brickExisted) {
                createdBricks.push_back(TouchedBrick{coord, index});
            }
            if (!pageExisted && m_world.pageSlot(page) != kBrickEmpty) {
                createdPages.push_back(page);
            }
            if (origin == EditOrigin::Generation && m_world.contentEvictions() != evictionsBefore) {
                // The page ring aliased a page that had revealed terrain:
                // generation must never lose world content (D11). An
                // Origin::Edit eviction is a normal eviction (D8).
                dropReservations(m_world, createdBricks, createdPages);
                return std::unexpected(ErrorCode::WorldDoesNotFit);
            }
        }
        targets.push_back(index);
    }

    // Phase 2 — write-ahead: the journal block lands (and is synced) before any
    // voxel changes. A failing sink drops the reservations and returns before
    // anything was written. A sink whose sync fails must not expose the block
    // (see Journal.h), so a failed apply never leaves a phantom record.
    if (origin == EditOrigin::Edit) {
        std::vector<JournalRecord> records;
        records.reserve(batch.size());
        for (const VoxelEdit &edit : batch) {
            records.push_back(JournalRecord{edit.x, edit.y, edit.z, edit.voxel, m_nextSeq});
        }
        if (auto appended = m_sink->append(records); !appended) {
            dropReservations(m_world, createdBricks, createdPages);
            return appended;
        }
        if (auto synced = m_sink->sync(); !synced) {
            dropReservations(m_world, createdBricks, createdPages);
            return synced;
        }
    }

    // Phase 3 — commit: the writes cannot fail, so the block written in phase 2
    // always describes a mutation that happened. Touched bricks are published
    // together, exactly like revealPending(), so a brick never shows up half
    // edited.
    for (std::size_t i = 0; i < batch.size(); ++i) {
        const VoxelEdit &edit = batch[i];
        const std::array<i32, 3> local{voxelLocalInBrick(edit.x), voxelLocalInBrick(edit.y),
                                       voxelLocalInBrick(edit.z)};
        m_world.writeLocal(targets[i], IVec3{local[0], local[1], local[2]},
                           PackedVoxel{edit.voxel});
        m_dirtyPages.push_back(worldToPage(edit.x, edit.y, edit.z));
    }
    for (const TouchedBrick &brick : touched) {
        m_world.publishBrick(brick.coord);
    }

    std::sort(m_dirtyPages.begin(), m_dirtyPages.end());
    m_dirtyPages.erase(std::unique(m_dirtyPages.begin(), m_dirtyPages.end()), m_dirtyPages.end());
    if (origin == EditOrigin::Edit) {
        ++m_nextSeq;
    }
    return {};
}

} // namespace ara
