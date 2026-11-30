#pragma once
// ara-engine: sparse brick map — the CPU-side world store
//
// Three contiguous arrays hold the whole resident world and are laid out
// byte-for-byte as the GPU consumes them:
//   pool       capacity × 256 u32  (1024 B)  voxels, 2 per word, Morton order
//   occupancy  capacity × 16  u32  (  64 B)  512 bits, one per voxel
//   headers    capacity × 16  B    (  16 B)  per-brick metadata
// Per brick that is 1104 B (see kBytesPerBrick). The top grid is separate:
// a 128³ ring of u32 pool indices, wrapping modulo 128 on every axis.
//
// Residency is managed in pages of 4³ bricks (32³ voxels, 64 bricks), the
// allocation unit of the pool, of dirty tracking, of page hashing and of the
// journal. A page owns 64 contiguous pool slots and is identified in world
// space by an i64 PageCoord; the 32³ page ring below is only a cache, so the
// wrap never leaks out of src/world/.

#include "core/Base.h"
#include "core/Types.h"
#include "world/Morton.h"
#include "world/Voxel.h"

#include <map>
#include <span>
#include <vector>

namespace ara {

// Per-brick metadata, 16 B, uploaded as-is next to the pool and occupancy.
struct BrickHeader {
    // Brick coordinate packed as 9 bits per axis plus 3 bits of LOD. The axes are
    // unsigned by design: only the low 9 bits survive, so a negative brick
    // coordinate reads back as its 0..511 equivalent (brick -1 -> 511) and the
    // top grid, not this field, is what resolves the wrapping ring. Nothing
    // consumes it on the GPU yet; whoever does must treat x/y/z as unsigned.
    u32 worldCoordPacked{0};
    u32 lastAccessFrame{0};
    u32 solidCount{0};
    u32 reserved{0};

    static constexpr u32 packCoord(u32 x, u32 y, u32 z, u32 lod = 0) {
        return (x & 0x1FFu) | ((y & 0x1FFu) << 9) | ((z & 0x1FFu) << 18) | ((lod & 0x7u) << 27);
    }
    static constexpr IVec3 unpackCoord(u32 packed) {
        const u32 p = packed & 0x07FFFFFFu;
        return {static_cast<i32>(p & 0x1FFu), static_cast<i32>((p >> 9) & 0x1FFu),
                static_cast<i32>((p >> 18) & 0x1FFu)};
    }
};
static_assert(sizeof(BrickHeader) == 16, "BrickHeader must stay exactly 16 bytes");

// Wrap a brick coordinate into the top grid's 0..127 range.
constexpr i32 wrapTopGrid(i32 value) {
    const i32 wrapped = value % kTopGridSize;
    return wrapped < 0 ? wrapped + kTopGridSize : wrapped;
}

// Same wrap for the i64 coordinates the edit layer speaks.
constexpr i32 wrapTopGrid64(i64 value) {
    const i64 wrapped = value % kTopGridSize;
    return static_cast<i32>(wrapped < 0 ? wrapped + kTopGridSize : wrapped);
}

// Pages in one ring axis (128 bricks / 4 bricks per page) and the ring size.
inline constexpr i32 kPageRingSize = kTopGridSize / kPageBricksPerAxis; // 32
inline constexpr std::size_t kPageRingVolume =
    std::size_t{kPageRingSize} * std::size_t{kPageRingSize} * std::size_t{kPageRingSize};

class BrickMap {
  public:
    // Resident cost of one brick: pool + occupancy + header. This is the number
    // to divide a VRAM/RAM budget by — not a wgpu buffer limit.
    static constexpr std::size_t kPoolBytesPerBrick = 1024;
    static constexpr std::size_t kOccupancyBytesPerBrick = 64;
    static constexpr std::size_t kHeaderBytesPerBrick = 16;
    static constexpr std::size_t kBytesPerBrick =
        kPoolBytesPerBrick + kOccupancyBytesPerBrick + kHeaderBytesPerBrick;
    static constexpr std::size_t kWordsPerBrick = kPoolBytesPerBrick / sizeof(u32); // 256
    static constexpr std::size_t kOccupancyWordsPerBrick = kOccupancyBytesPerBrick / sizeof(u32);

    // How many bricks fit in `bytes`, rounded down to whole pages of 64 bricks:
    // the pool is only indexable in page granularity, so a partial page is not
    // addressable (for 256 MiB: 243.136 bricks = 3.799 pages).
    static constexpr std::size_t bricksForBudget(std::size_t bytes) noexcept {
        return (bytes / kBytesPerBrick) / kBricksPerPage * kBricksPerPage;
    }

    // `capacity` is in bricks and is rounded down to a whole number of pages.
    explicit BrickMap(std::size_t capacity);

    BrickMap(const BrickMap &) = delete;
    BrickMap &operator=(const BrickMap &) = delete;
    BrickMap(BrickMap &&) noexcept = default;
    BrickMap &operator=(BrickMap &&) noexcept = default;
    ~BrickMap() = default;

    [[nodiscard]] std::size_t capacity() const noexcept { return m_capacity; }
    [[nodiscard]] std::size_t capacityPages() const noexcept { return m_capacityPages; }
    // Bricks with an entry in the top grid (published; a pending brick does not
    // count). This is the historical `bricks_allocated` measure.
    [[nodiscard]] std::size_t allocatedCount() const noexcept;
    // Pages holding at least one published brick.
    [[nodiscard]] std::size_t pagesResident() const noexcept;
    // Page evictions that discarded at least one published brick. Generation
    // compares it before and after an apply to fail closed (D11) instead of
    // losing terrain; an Origin::Edit eviction is a normal eviction (D8).
    [[nodiscard]] std::size_t contentEvictions() const noexcept { return m_contentEvictions; }
    [[nodiscard]] f32 utilization() const noexcept;

    // Top grid index for a brick coordinate; wraps modulo 128 on all axes.
    static constexpr std::size_t topGridIndex(IVec3 brickCoord) noexcept {
        const std::size_t x = static_cast<std::size_t>(wrapTopGrid(brickCoord.x));
        const std::size_t y = static_cast<std::size_t>(wrapTopGrid(brickCoord.y));
        const std::size_t z = static_cast<std::size_t>(wrapTopGrid(brickCoord.z));
        return z * std::size_t{kTopGridSize} * std::size_t{kTopGridSize} +
               y * std::size_t{kTopGridSize} + x;
    }
    static constexpr std::size_t topGridIndex(BrickCoord64 brickCoord) noexcept {
        const std::size_t x = static_cast<std::size_t>(wrapTopGrid64(brickCoord.x));
        const std::size_t y = static_cast<std::size_t>(wrapTopGrid64(brickCoord.y));
        const std::size_t z = static_cast<std::size_t>(wrapTopGrid64(brickCoord.z));
        return z * std::size_t{kTopGridSize} * std::size_t{kTopGridSize} +
               y * std::size_t{kTopGridSize} + x;
    }

    // Pool index of the brick published at `brickCoord`, or kBrickEmpty.
    [[nodiscard]] BrickIndex brickAt(IVec3 brickCoord) const noexcept;

    // ── Pages ──────────────────────────────────────────────────────
    // Make `page` resident: returns its page slot (0..capacityPages-1) or
    // kBrickEmpty when the pool is exhausted. Idempotent. When the page ring
    // cell is held by a different page, that page is evicted first (D8): its
    // 64 bricks lose their top grid entries and its slots are reused.
    BrickIndex allocatePage(PageCoord page);

    // Evict a page: clear its 64 top grid entries, drop its pending reveals and
    // return its slots to the free list. No-op if not resident.
    void releasePage(PageCoord page);

    // Zero pool, occupancy and header of all 64 bricks of a page slot (D5).
    void resetPage(BrickIndex pageSlot) noexcept;

    // Page slot holding `page`, or kBrickEmpty.
    [[nodiscard]] BrickIndex pageSlot(PageCoord page) const noexcept;

    // ── Planning (read-only) ──────────────────────────────────────
    // These let world::Edits prove a batch fits before it mutates anything, so
    // no page is evicted (and no brick reserved) ahead of the durable journal
    // block. They never change the store.
    //
    // Ring cell a page maps to in the 32³ page cache (wrap modulo 32).
    [[nodiscard]] static std::size_t ringCellIndex(PageCoord page) noexcept {
        return ringPageIndex(page);
    }
    // Whether some page currently holds ring cell `cell`.
    [[nodiscard]] bool ringCellOccupied(std::size_t cell) const noexcept {
        return m_ringOccupied[cell] != 0;
    }
    // Page currently holding ring cell `cell` (call only when occupied).
    [[nodiscard]] PageCoord ringCellPage(std::size_t cell) const noexcept {
        return m_ringPage[cell];
    }
    // Free page slots left in the pool.
    [[nodiscard]] std::size_t freePageCount() const noexcept { return m_pageFreeList.size(); }
    // Whether the page currently holds at least one published brick.
    [[nodiscard]] bool pageHasPublishedContent(PageCoord page) const noexcept;

    // FNV-1a 64 of the page content (occupancy then pool, brick order
    // bx-fastest). Only content: no slot, free list, capacity, access frame,
    // reserved or pending bits. A non-resident page hashes as all-zero content.
    [[nodiscard]] u64 pageHash(PageCoord page) const noexcept;

    // FNV-1a 64 over the resident pages with at least one published brick,
    // ordered by (x, y, z) and fed as (PageCoord, pageHash). Independent of the
    // capacity and of where each page sits in the pool.
    [[nodiscard]] u64 worldHash() const noexcept;

    // ── Bricks ─────────────────────────────────────────────────────
    // Allocate a brick and publish it immediately. kBrickEmpty on failure (pool
    // exhausted or the slot already holds a brick).
    BrickIndex allocate(IVec3 brickCoord);

    // Two-phase allocation: reserve a cleared brick and leave the top grid slot
    // empty until revealPending()/publishBrick(). Voxels may be written meanwhile
    // through setVoxel(); readers keep seeing the coarse/absent state until the
    // reveal, so a brick never appears half generated.
    BrickIndex beginGeneration(IVec3 brickCoord);

    // Existing brick (published or pending) for a world-space brick coordinate,
    // or kBrickEmpty. Const lookup: it never allocates.
    [[nodiscard]] BrickIndex findBrickForWrite(BrickCoord64 brickCoord) const noexcept;
    [[nodiscard]] BrickIndex findBrickForWrite(IVec3 brickCoord) const noexcept;

    // Existing brick (published or pending) for a world-space brick coordinate,
    // or allocate its page and reserve it. Used by world::Edits, which speaks
    // i64 and must be able to touch a page outside the current ring window.
    BrickIndex ensureBrickForWrite(BrickCoord64 brickCoord);

    void revealPending() noexcept;
    // Publish one pending brick (no-op if it is not pending).
    void publishBrick(BrickCoord64 brickCoord) noexcept;

    // Return the brick at `brickCoord` to the absent state. The pool contents are
    // deliberately not cleared — the top grid slot is what invalidates the brick,
    // and the next allocation clears it. The page itself stays resident.
    void release(IVec3 brickCoord) noexcept;
    // Same, for the i64 coordinate world::Edits speaks (published or pending).
    void releaseBrick(BrickCoord64 brickCoord) noexcept;

    // Voxel access in world voxel coordinates. Reads outside any published brick
    // return air. Writes succeed when the target brick is allocated (published or
    // pending), and fail when it is not.
    [[nodiscard]] PackedVoxel voxelAt(IVec3 world) const noexcept;
    bool setVoxel(IVec3 world, PackedVoxel voxel) noexcept;

    // Write a local (0..7 per axis) voxel into a brick returned by
    // ensureBrickForWrite/beginGeneration; the i64 edit path lands here.
    bool writeLocal(BrickIndex index, IVec3 local, PackedVoxel voxel) noexcept;

    // Bulk-upload views.
    [[nodiscard]] std::span<const u32> topGridData() const noexcept { return m_topGrid; }
    [[nodiscard]] std::span<const u32> poolData() const noexcept { return m_pool; }
    [[nodiscard]] std::span<const u32> occupancyData() const noexcept { return m_occupancy; }
    [[nodiscard]] std::span<const BrickHeader> headerData() const noexcept { return m_headers; }

    [[nodiscard]] std::size_t poolBytes() const noexcept { return m_pool.size() * sizeof(u32); }
    [[nodiscard]] std::size_t occupancyBytes() const noexcept {
        return m_occupancy.size() * sizeof(u32);
    }
    [[nodiscard]] std::size_t headerBytes() const noexcept {
        return m_headers.size() * sizeof(BrickHeader);
    }

  private:
    struct PendingReveal {
        std::size_t slot{0};
        BrickIndex index{kBrickEmpty};
    };

    void resetBrick(BrickIndex index, BrickCoord64 brickCoord) noexcept;
    [[nodiscard]] PackedVoxel voxelInBrick(BrickIndex index, IVec3 local) const noexcept;
    bool setVoxelInBrick(BrickIndex index, IVec3 local, PackedVoxel voxel) noexcept;
    void evictPage(PageCoord page);
    [[nodiscard]] static std::size_t ringPageIndex(PageCoord page) noexcept;
    [[nodiscard]] bool pageHasPublishedBrick(BrickIndex pageSlot) const noexcept;
    [[nodiscard]] u64 pageContentHash(BrickIndex pageSlot) const noexcept;

    std::size_t m_capacity{0};
    std::size_t m_capacityPages{0};
    std::vector<u32> m_topGrid;
    std::vector<u32> m_pool;
    std::vector<u32> m_occupancy;
    std::vector<BrickHeader> m_headers;
    std::vector<PendingReveal> m_pendingReveals;
    std::size_t m_contentEvictions{0};
    // Page residency: world page coord -> pool page slot, and the pool side.
    std::map<PageCoord, BrickIndex> m_pageSlots;
    std::vector<BrickIndex> m_pageFreeList;
    std::vector<PageCoord> m_slotPage;
    // 32³ ring of page coords (the cache; the wrap stays here).
    std::vector<PageCoord> m_ringPage;
    std::vector<u8> m_ringOccupied;
};

} // namespace ara
