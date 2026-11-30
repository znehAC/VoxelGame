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

// FNV-1a 64, fed byte by byte in little-endian order so the value is stable
// across hosts and independent of the compiler's struct layout.
struct Fnv64 {
    u64 value{1469598103934665603ull};

    void byte(u8 data) noexcept {
        value ^= data;
        value *= 1099511628211ull;
    }
    void u32le(u32 word) noexcept {
        for (u32 shift = 0; shift < 32; shift += 8) {
            byte(static_cast<u8>((word >> shift) & 0xFFu));
        }
    }
    void u64le(u64 word) noexcept {
        for (u32 shift = 0; shift < 64; shift += 8) {
            byte(static_cast<u8>((word >> shift) & 0xFFu));
        }
    }
    void i64le(i64 word) noexcept { u64le(static_cast<u64>(word)); }
};

// Hash of a page whose 64 bricks are all zero (D6: an empty page is content).
u64 zeroPageHash() noexcept {
    Fnv64 hash;
    constexpr std::size_t kWords =
        kBricksPerPage * (BrickMap::kOccupancyWordsPerBrick + BrickMap::kWordsPerBrick);
    for (std::size_t i = 0; i < kWords; ++i) {
        hash.u32le(0);
    }
    return hash.value;
}

} // namespace

BrickMap::BrickMap(std::size_t capacity)
    : m_capacity(capacity / kBricksPerPage * kBricksPerPage),
      m_capacityPages(m_capacity / kBricksPerPage), m_topGrid(kTopGridVolume, kBrickEmpty),
      m_pool(m_capacity * kWordsPerBrick, 0), m_occupancy(m_capacity * kOccupancyWordsPerBrick, 0),
      m_headers(m_capacity), m_slotPage(m_capacityPages), m_ringPage(kPageRingVolume),
      m_ringOccupied(kPageRingVolume, 0) {
    // Descending so the first pop_back() hands out page slot 0.
    m_pageFreeList.reserve(m_capacityPages);
    for (std::size_t i = m_capacityPages; i-- > 0;) {
        m_pageFreeList.push_back(static_cast<BrickIndex>(i));
    }
}

f32 BrickMap::utilization() const noexcept {
    if (m_capacity == 0) {
        return 0.0f;
    }
    return static_cast<f32>(allocatedCount()) / static_cast<f32>(m_capacity);
}

std::size_t BrickMap::allocatedCount() const noexcept {
    std::size_t count = 0;
    for (const u32 index : m_topGrid) {
        if (index != kBrickEmpty) {
            ++count;
        }
    }
    return count;
}

std::size_t BrickMap::pagesResident() const noexcept {
    std::size_t count = 0;
    for (const auto &[page, slot] : m_pageSlots) {
        (void)page;
        if (pageHasPublishedBrick(slot)) {
            ++count;
        }
    }
    return count;
}

BrickIndex BrickMap::brickAt(IVec3 brickCoord) const noexcept {
    return m_topGrid[topGridIndex(brickCoord)];
}

std::size_t BrickMap::ringPageIndex(PageCoord page) noexcept {
    const auto wrap = [](i64 value) {
        const i64 wrapped = value % kPageRingSize;
        return static_cast<std::size_t>(wrapped < 0 ? wrapped + kPageRingSize : wrapped);
    };
    return wrap(page.z) * std::size_t{kPageRingSize} * std::size_t{kPageRingSize} +
           wrap(page.y) * std::size_t{kPageRingSize} + wrap(page.x);
}

void BrickMap::resetPage(BrickIndex pageSlot) noexcept {
    const std::size_t first = static_cast<std::size_t>(pageSlot) * kBricksPerPage;
    for (std::size_t i = 0; i < kBricksPerPage; ++i) {
        const std::size_t wordBase = (first + i) * kWordsPerBrick;
        for (std::size_t w = 0; w < kWordsPerBrick; ++w) {
            m_pool[wordBase + w] = 0;
        }
        const std::size_t occBase = (first + i) * kOccupancyWordsPerBrick;
        for (std::size_t w = 0; w < kOccupancyWordsPerBrick; ++w) {
            m_occupancy[occBase + w] = 0;
        }
        m_headers[first + i] = BrickHeader{};
    }
    // A reset page owns no reveal: drop anything still pending in it.
    const BrickIndex low = pageSlot * static_cast<BrickIndex>(kBricksPerPage);
    const BrickIndex high = low + static_cast<BrickIndex>(kBricksPerPage);
    m_pendingReveals.erase(std::remove_if(m_pendingReveals.begin(), m_pendingReveals.end(),
                                          [low, high](const PendingReveal &pending) {
                                              return pending.index >= low && pending.index < high;
                                          }),
                           m_pendingReveals.end());
}

void BrickMap::resetBrick(BrickIndex index, BrickCoord64 brickCoord) noexcept {
    const std::size_t wordBase = static_cast<std::size_t>(index) * kWordsPerBrick;
    for (std::size_t i = 0; i < kWordsPerBrick; ++i) {
        m_pool[wordBase + i] = 0;
    }
    const std::size_t occBase = static_cast<std::size_t>(index) * kOccupancyWordsPerBrick;
    for (std::size_t i = 0; i < kOccupancyWordsPerBrick; ++i) {
        m_occupancy[occBase + i] = 0;
    }
    BrickHeader header{};
    header.worldCoordPacked = BrickHeader::packCoord(static_cast<u32>(brickCoord.x & 0x1FFu),
                                                     static_cast<u32>(brickCoord.y & 0x1FFu),
                                                     static_cast<u32>(brickCoord.z & 0x1FFu));
    m_headers[index] = header;
}

void BrickMap::evictPage(PageCoord page) {
    const auto it = m_pageSlots.find(page);
    if (it == m_pageSlots.end()) {
        return;
    }
    const BrickIndex slot = it->second;
    if (pageHasPublishedBrick(slot)) {
        ++m_contentEvictions; // revealed terrain is about to be lost
    }

    // Clear every brick of this page from the top grid; those ring cells belong
    // to this page only, so no other page's published brick is touched.
    for (i32 bz = 0; bz < kPageBricksPerAxis; ++bz) {
        for (i32 by = 0; by < kPageBricksPerAxis; ++by) {
            for (i32 bx = 0; bx < kPageBricksPerAxis; ++bx) {
                const BrickCoord64 brick{page.x * kPageBricksPerAxis + bx,
                                         page.y * kPageBricksPerAxis + by,
                                         page.z * kPageBricksPerAxis + bz};
                m_topGrid[topGridIndex(brick)] = kBrickEmpty;
            }
        }
    }
    const BrickIndex low = slot * static_cast<BrickIndex>(kBricksPerPage);
    const BrickIndex high = low + static_cast<BrickIndex>(kBricksPerPage);
    m_pendingReveals.erase(std::remove_if(m_pendingReveals.begin(), m_pendingReveals.end(),
                                          [low, high](const PendingReveal &pending) {
                                              return pending.index >= low && pending.index < high;
                                          }),
                           m_pendingReveals.end());

    m_ringOccupied[ringPageIndex(page)] = 0;
    m_pageSlots.erase(it);
    m_pageFreeList.push_back(slot);
}

BrickIndex BrickMap::allocatePage(PageCoord page) {
    const auto resident = m_pageSlots.find(page);
    if (resident != m_pageSlots.end()) {
        return resident->second;
    }
    const std::size_t ring = ringPageIndex(page);
    if (m_ringOccupied[ring] != 0) {
        // The ring cell is a cache: another page alias lives there and is
        // evicted deterministically by access order (D8).
        evictPage(m_ringPage[ring]);
    }
    if (m_pageFreeList.empty()) {
        return kBrickEmpty;
    }
    const BrickIndex slot = m_pageFreeList.back();
    m_pageFreeList.pop_back();
    resetPage(slot);
    m_pageSlots.emplace(page, slot);
    m_slotPage[slot] = page;
    m_ringPage[ring] = page;
    m_ringOccupied[ring] = 1;
    return slot;
}

void BrickMap::releasePage(PageCoord page) { evictPage(page); }

BrickIndex BrickMap::pageSlot(PageCoord page) const noexcept {
    const auto it = m_pageSlots.find(page);
    return it == m_pageSlots.end() ? kBrickEmpty : it->second;
}

bool BrickMap::pageHasPublishedContent(PageCoord page) const noexcept {
    const BrickIndex slot = pageSlot(page);
    return slot != kBrickEmpty && pageHasPublishedBrick(slot);
}

bool BrickMap::pageHasPublishedBrick(BrickIndex pageSlotIndex) const noexcept {
    const PageCoord page = m_slotPage[pageSlotIndex];
    for (i32 bz = 0; bz < kPageBricksPerAxis; ++bz) {
        for (i32 by = 0; by < kPageBricksPerAxis; ++by) {
            for (i32 bx = 0; bx < kPageBricksPerAxis; ++bx) {
                const BrickCoord64 brick{page.x * kPageBricksPerAxis + bx,
                                         page.y * kPageBricksPerAxis + by,
                                         page.z * kPageBricksPerAxis + bz};
                if (m_topGrid[topGridIndex(brick)] != kBrickEmpty) {
                    return true;
                }
            }
        }
    }
    return false;
}

u64 BrickMap::pageContentHash(BrickIndex pageSlotIndex) const noexcept {
    Fnv64 hash;
    const std::size_t base = static_cast<std::size_t>(pageSlotIndex) * kBricksPerPage;
    // Fixed brick order: x fastest, then y, then z. Occupancy first, pool next.
    for (i32 bz = 0; bz < kPageBricksPerAxis; ++bz) {
        for (i32 by = 0; by < kPageBricksPerAxis; ++by) {
            for (i32 bx = 0; bx < kPageBricksPerAxis; ++bx) {
                const std::size_t brick = base + brickIndexInPage(bx, by, bz);
                const std::size_t occBase = brick * kOccupancyWordsPerBrick;
                for (std::size_t w = 0; w < kOccupancyWordsPerBrick; ++w) {
                    hash.u32le(m_occupancy[occBase + w]);
                }
                const std::size_t poolBase = brick * kWordsPerBrick;
                for (std::size_t w = 0; w < kWordsPerBrick; ++w) {
                    hash.u32le(m_pool[poolBase + w]);
                }
            }
        }
    }
    return hash.value;
}

u64 BrickMap::pageHash(PageCoord page) const noexcept {
    const BrickIndex slot = pageSlot(page);
    if (slot == kBrickEmpty) {
        return zeroPageHash();
    }
    return pageContentHash(slot);
}

u64 BrickMap::worldHash() const noexcept {
    Fnv64 hash;
    // std::map iterates in PageCoord operator< order, which is (x, y, z).
    for (const auto &[page, slot] : m_pageSlots) {
        if (!pageHasPublishedBrick(slot)) {
            continue;
        }
        hash.i64le(page.x);
        hash.i64le(page.y);
        hash.i64le(page.z);
        hash.u64le(pageContentHash(slot));
    }
    return hash.value;
}

BrickIndex BrickMap::findBrickForWrite(BrickCoord64 brickCoord) const noexcept {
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

BrickIndex BrickMap::findBrickForWrite(IVec3 brickCoord) const noexcept {
    return findBrickForWrite(BrickCoord64{brickCoord.x, brickCoord.y, brickCoord.z});
}

BrickIndex BrickMap::ensureBrickForWrite(BrickCoord64 brickCoord) {
    const PageCoord page = brickToPage(brickCoord);
    const std::size_t ring = ringPageIndex(page);
    if (m_ringOccupied[ring] != 0 && !(m_ringPage[ring] == page)) {
        // The ring cell is a cache: a different page aliases it. Evict before
        // trusting any published brick at this ring slot (D8).
        evictPage(m_ringPage[ring]);
    }
    const BrickIndex existing = findBrickForWrite(brickCoord);
    if (existing != kBrickEmpty) {
        return existing;
    }
    const BrickIndex slot = allocatePage(page);
    if (slot == kBrickEmpty) {
        return kBrickEmpty;
    }
    const std::size_t topSlot = topGridIndex(brickCoord);
    if (m_topGrid[topSlot] != kBrickEmpty) {
        return m_topGrid[topSlot];
    }
    const i32 bx = brickLocalInPage(brickCoord.x, page.x);
    const i32 by = brickLocalInPage(brickCoord.y, page.y);
    const i32 bz = brickLocalInPage(brickCoord.z, page.z);
    const BrickIndex index = slot * static_cast<BrickIndex>(kBricksPerPage) +
                             static_cast<BrickIndex>(brickIndexInPage(bx, by, bz));
    resetBrick(index, brickCoord);
    m_pendingReveals.push_back(PendingReveal{topSlot, index});
    return index;
}

BrickIndex BrickMap::beginGeneration(IVec3 brickCoord) {
    const BrickCoord64 brick{brickCoord.x, brickCoord.y, brickCoord.z};
    const PageCoord page = brickToPage(brick);
    const std::size_t ring = ringPageIndex(page);
    const bool pageResident = m_ringOccupied[ring] != 0 && m_ringPage[ring] == page;
    if (pageResident && findBrickForWrite(brick) != kBrickEmpty) {
        return kBrickEmpty;
    }
    return ensureBrickForWrite(brick);
}

void BrickMap::publishBrick(BrickCoord64 brickCoord) noexcept {
    const std::size_t slot = topGridIndex(brickCoord);
    for (std::size_t i = 0; i < m_pendingReveals.size(); ++i) {
        if (m_pendingReveals[i].slot == slot) {
            m_topGrid[slot] = m_pendingReveals[i].index;
            m_pendingReveals.erase(m_pendingReveals.begin() + static_cast<std::ptrdiff_t>(i));
            return;
        }
    }
}

void BrickMap::revealPending() noexcept {
    for (const PendingReveal &pending : m_pendingReveals) {
        m_topGrid[pending.slot] = pending.index;
    }
    m_pendingReveals.clear();
}

BrickIndex BrickMap::allocate(IVec3 brickCoord) {
    const BrickCoord64 brick{brickCoord.x, brickCoord.y, brickCoord.z};
    const BrickIndex index = beginGeneration(brickCoord);
    if (index == kBrickEmpty) {
        return kBrickEmpty;
    }
    publishBrick(brick);
    return index;
}

void BrickMap::releaseBrick(BrickCoord64 brickCoord) noexcept {
    const std::size_t slot = topGridIndex(brickCoord);
    const BrickIndex published = m_topGrid[slot];
    if (published != kBrickEmpty) {
        m_topGrid[slot] = kBrickEmpty;
        return;
    }
    // Nothing published: it may still be a pending (unrevealed) brick.
    for (std::size_t i = 0; i < m_pendingReveals.size(); ++i) {
        if (m_pendingReveals[i].slot == slot) {
            m_pendingReveals.erase(m_pendingReveals.begin() + static_cast<std::ptrdiff_t>(i));
            return;
        }
    }
}

void BrickMap::release(IVec3 brickCoord) noexcept {
    releaseBrick(BrickCoord64{brickCoord.x, brickCoord.y, brickCoord.z});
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

bool BrickMap::writeLocal(BrickIndex index, IVec3 local, PackedVoxel voxel) noexcept {
    return setVoxelInBrick(index, local, voxel);
}

bool BrickMap::setVoxel(IVec3 world, PackedVoxel voxel) noexcept {
    const BrickIndex index = findBrickForWrite(worldToBrick(world));
    if (index == kBrickEmpty) {
        return false;
    }
    return setVoxelInBrick(index, worldToLocal(world), voxel);
}

} // namespace ara
