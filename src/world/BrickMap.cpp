// ara-engine: sparse brick map implementation (CPU store, no GPU calls)

#include "world/BrickMap.h"

namespace ara {
namespace {

constexpr u32 kWordMask = 0xFFFFu;

constexpr PackedVoxel unpackLo(u32 word) noexcept {
    return PackedVoxel{static_cast<u16>(word & kWordMask)};
}

constexpr PackedVoxel unpackHi(u32 word) noexcept {
    return PackedVoxel{static_cast<u16>((word >> 16) & kWordMask)};
}

} // namespace

BrickMap::BrickMap(std::size_t capacity)
    : m_capacity(capacity), m_topGrid(kTopGridVolume, kBrickEmpty),
      m_pool(capacity * kWordsPerBrick, 0), m_occupancy(capacity * kOccupancyWordsPerBrick, 0),
      m_headers(capacity) {
    // Descending so the first pop_back() hands out brick 0, like the prototype.
    m_freeList.reserve(capacity);
    for (std::size_t i = capacity; i-- > 0;) {
        m_freeList.push_back(static_cast<u32>(i));
    }
}

f32 BrickMap::utilization() const noexcept {
    if (m_capacity == 0) {
        return 0.0f;
    }
    return static_cast<f32>(allocatedCount()) / static_cast<f32>(m_capacity);
}

BrickIndex BrickMap::brickAt(IVec3 brickCoord) const noexcept {
    return m_topGrid[topGridIndex(brickCoord)];
}

BrickIndex BrickMap::takeFreeBrick() noexcept {
    if (m_freeList.empty()) {
        return kBrickEmpty;
    }
    const BrickIndex index = m_freeList.back();
    m_freeList.pop_back();
    return index;
}

void BrickMap::resetBrick(BrickIndex index, IVec3 brickCoord) noexcept {
    const std::size_t wordBase = static_cast<std::size_t>(index) * kWordsPerBrick;
    for (std::size_t i = 0; i < kWordsPerBrick; ++i) {
        m_pool[wordBase + i] = 0;
    }
    const std::size_t occBase = static_cast<std::size_t>(index) * kOccupancyWordsPerBrick;
    for (std::size_t i = 0; i < kOccupancyWordsPerBrick; ++i) {
        m_occupancy[occBase + i] = 0;
    }
    BrickHeader header{};
    header.worldCoordPacked =
        BrickHeader::packCoord(static_cast<u32>(brickCoord.x), static_cast<u32>(brickCoord.y),
                               static_cast<u32>(brickCoord.z));
    m_headers[index] = header;
}

BrickIndex BrickMap::allocate(IVec3 brickCoord) {
    const std::size_t slot = topGridIndex(brickCoord);
    if (m_topGrid[slot] != kBrickEmpty) {
        return kBrickEmpty;
    }
    // A pending brick is not published in the top grid yet, but it already owns a
    // pool index and a slot: allocating over it would hand out a second index for
    // the same slot, and revealPending() would later overwrite the slot with the
    // pending one, orphaning the first (its voxels lost, never returned to the
    // free list). Same check beginGeneration() makes.
    for (const PendingReveal &pending : m_pendingReveals) {
        if (pending.slot == slot) {
            return kBrickEmpty;
        }
    }
    const BrickIndex index = takeFreeBrick();
    if (index == kBrickEmpty) {
        return kBrickEmpty;
    }
    resetBrick(index, brickCoord);
    m_topGrid[slot] = index;
    return index;
}

BrickIndex BrickMap::beginGeneration(IVec3 brickCoord) {
    const std::size_t slot = topGridIndex(brickCoord);
    if (m_topGrid[slot] != kBrickEmpty) {
        return kBrickEmpty;
    }
    for (const PendingReveal &pending : m_pendingReveals) {
        if (pending.slot == slot) {
            return kBrickEmpty;
        }
    }
    const BrickIndex index = takeFreeBrick();
    if (index == kBrickEmpty) {
        return kBrickEmpty;
    }
    resetBrick(index, brickCoord);
    m_pendingReveals.push_back(PendingReveal{slot, index});
    return index;
}

void BrickMap::revealPending() noexcept {
    for (const PendingReveal &pending : m_pendingReveals) {
        m_topGrid[pending.slot] = pending.index;
    }
    m_pendingReveals.clear();
}

void BrickMap::release(IVec3 brickCoord) noexcept {
    const std::size_t slot = topGridIndex(brickCoord);
    const BrickIndex published = m_topGrid[slot];
    if (published != kBrickEmpty) {
        m_topGrid[slot] = kBrickEmpty;
        m_freeList.push_back(published);
        return;
    }
    // Nothing published: it may still be a pending (unrevealed) brick.
    for (std::size_t i = 0; i < m_pendingReveals.size(); ++i) {
        if (m_pendingReveals[i].slot == slot) {
            m_freeList.push_back(m_pendingReveals[i].index);
            m_pendingReveals.erase(m_pendingReveals.begin() + static_cast<std::ptrdiff_t>(i));
            return;
        }
    }
}

BrickIndex BrickMap::findBrickForWrite(IVec3 brickCoord) const noexcept {
    const std::size_t slot = topGridIndex(brickCoord);
    const BrickIndex published = m_topGrid[slot];
    if (published != kBrickEmpty) {
        return published;
    }
    for (const PendingReveal &pending : m_pendingReveals) {
        if (pending.slot == slot) {
            return pending.index;
        }
    }
    return kBrickEmpty;
}

PackedVoxel BrickMap::voxelInBrick(BrickIndex index, IVec3 local) const noexcept {
    const u32 morton = mortonEncode(static_cast<u32>(local.x), static_cast<u32>(local.y),
                                    static_cast<u32>(local.z));
    const std::size_t wordIndex = static_cast<std::size_t>(index) * kWordsPerBrick + (morton >> 1);
    const u32 word = m_pool[wordIndex];
    return (morton & 1u) != 0 ? unpackHi(word) : unpackLo(word);
}

PackedVoxel BrickMap::voxelAt(IVec3 world) const noexcept {
    const BrickIndex index = brickAt(worldToBrick(world));
    if (index == kBrickEmpty) {
        return PackedVoxel::air();
    }
    return voxelInBrick(index, worldToLocal(world));
}

bool BrickMap::setVoxelInBrick(BrickIndex index, IVec3 local, PackedVoxel voxel) noexcept {
    const u32 morton = mortonEncode(static_cast<u32>(local.x), static_cast<u32>(local.y),
                                    static_cast<u32>(local.z));
    const std::size_t wordIndex = static_cast<std::size_t>(index) * kWordsPerBrick + (morton >> 1);
    u32 word = m_pool[wordIndex];
    const bool odd = (morton & 1u) != 0;
    const PackedVoxel previous = odd ? unpackHi(word) : unpackLo(word);

    if (previous.isAir() != voxel.isAir()) {
        const std::size_t occIndex =
            static_cast<std::size_t>(index) * kOccupancyWordsPerBrick + (morton >> 5);
        const u32 bit = 1u << (morton % 32u);
        if (voxel.isAir()) {
            m_occupancy[occIndex] &= ~bit;
            --m_headers[index].solidCount;
        } else {
            m_occupancy[occIndex] |= bit;
            ++m_headers[index].solidCount;
        }
    }

    if (odd) {
        word = (word & kWordMask) | (static_cast<u32>(voxel.packed) << 16);
    } else {
        word = (word & (kWordMask << 16)) | static_cast<u32>(voxel.packed);
    }
    m_pool[wordIndex] = word;
    return true;
}

bool BrickMap::setVoxel(IVec3 world, PackedVoxel voxel) noexcept {
    const BrickIndex index = findBrickForWrite(worldToBrick(world));
    if (index == kBrickEmpty) {
        return false;
    }
    return setVoxelInBrick(index, worldToLocal(world), voxel);
}

} // namespace ara
