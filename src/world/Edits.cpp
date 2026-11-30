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

} // namespace

Edits::Edits(BrickMap &world, JournalSink *sink) : m_world(world), m_sink(sink) {}

Result<void> Edits::apply(std::span<const VoxelEdit> batch, EditOrigin origin) {
    m_dirtyPages.clear();
    if (batch.empty()) {
        return {};
    }

    // Validate the whole batch before touching the store: an out-of-range
    // coordinate rejects the batch with nothing changed.
    for (const VoxelEdit &edit : batch) {
        if (!inEditRange(edit)) {
            return std::unexpected(ErrorCode::OutOfRange);
        }
    }
    if (origin == EditOrigin::Edit && m_sink == nullptr) {
        return std::unexpected(ErrorCode::InvalidArgument);
    }

    // Write-ahead: the journal block lands (and is synced) before the mutation.
    // A failing sink returns before anything in the store changed.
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

    std::vector<TouchedBrick> touched;
    touched.reserve(4);
    const std::size_t evictionsBefore = m_world.contentEvictions();
    for (const VoxelEdit &edit : batch) {
        const BrickCoord64 brick = worldToBrick64(edit.x, edit.y, edit.z);
        BrickIndex index = kBrickEmpty;
        for (const TouchedBrick &candidate : touched) {
            if (candidate.coord == brick) {
                index = candidate.index;
                break;
            }
        }
        if (index == kBrickEmpty) {
            index = m_world.ensureBrickForWrite(brick);
            if (index == kBrickEmpty) {
                // No page slot was left. During generation the world simply does
                // not fit the budget (D11); an edit cannot allocate (pool full).
                return std::unexpected(origin == EditOrigin::Generation ? ErrorCode::WorldDoesNotFit
                                                                        : ErrorCode::OutOfMemory);
            }
            if (origin == EditOrigin::Generation && m_world.contentEvictions() != evictionsBefore) {
                // The page ring aliased and dropped a page that had revealed
                // terrain: generation must never lose world content (D11). An
                // Origin::Edit eviction is normal (D8).
                return std::unexpected(ErrorCode::WorldDoesNotFit);
            }
            touched.push_back(TouchedBrick{brick, index});
        }
        const std::array<i32, 3> local{voxelLocalInBrick(edit.x), voxelLocalInBrick(edit.y),
                                       voxelLocalInBrick(edit.z)};
        m_world.writeLocal(index, IVec3{local[0], local[1], local[2]}, PackedVoxel{edit.voxel});
        m_dirtyPages.push_back(worldToPage(edit.x, edit.y, edit.z));
    }

    // Publish every touched brick at once, exactly like revealPending(): readers
    // never see a half-edited brick.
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
