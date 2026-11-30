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

#include "core/Base.h"
#include "core/Types.h"
#include "world/Morton.h"
#include "world/Voxel.h"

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

    // How many bricks fit in `bytes`, at kBytesPerBrick each.
    static constexpr std::size_t bricksForBudget(std::size_t bytes) noexcept {
        return bytes / kBytesPerBrick;
    }

    explicit BrickMap(std::size_t capacity);

    BrickMap(const BrickMap &) = delete;
    BrickMap &operator=(const BrickMap &) = delete;
    BrickMap(BrickMap &&) noexcept = default;
    BrickMap &operator=(BrickMap &&) noexcept = default;
    ~BrickMap() = default;

    [[nodiscard]] std::size_t capacity() const noexcept { return m_capacity; }
    [[nodiscard]] std::size_t allocatedCount() const noexcept {
        return m_capacity - m_freeList.size();
    }
    [[nodiscard]] f32 utilization() const noexcept;

    // Top grid index for a brick coordinate; wraps modulo 128 on all axes.
    static constexpr std::size_t topGridIndex(IVec3 brickCoord) noexcept {
        const std::size_t x = static_cast<std::size_t>(wrapTopGrid(brickCoord.x));
        const std::size_t y = static_cast<std::size_t>(wrapTopGrid(brickCoord.y));
        const std::size_t z = static_cast<std::size_t>(wrapTopGrid(brickCoord.z));
        return z * std::size_t{kTopGridSize} * std::size_t{kTopGridSize} +
               y * std::size_t{kTopGridSize} + x;
    }

    // Pool index of the brick published at `brickCoord`, or kBrickEmpty.
    [[nodiscard]] BrickIndex brickAt(IVec3 brickCoord) const noexcept;

    // Allocate a brick and publish it immediately. kBrickEmpty on failure (pool
    // exhausted or the slot already holds a brick).
    BrickIndex allocate(IVec3 brickCoord);

    // Two-phase allocation: reserve a cleared brick and leave the top grid slot
    // empty until revealPending(). Voxels may be written meanwhile through
    // setVoxel(); readers keep seeing the coarse/absent state until the reveal,
    // so a brick never appears half generated.
    BrickIndex beginGeneration(IVec3 brickCoord);
    void revealPending() noexcept;

    // Return the brick at `brickCoord` to the free list. The pool contents are
    // deliberately not cleared — the top grid slot is what invalidates the brick,
    // and the next allocation clears it. A pending (unrevealed) brick is removed
    // from the pending list too.
    void release(IVec3 brickCoord) noexcept;

    // Voxel access in world voxel coordinates. Reads outside any published brick
    // return air. Writes succeed when the target brick is allocated (published or
    // pending), and fail when it is not.
    [[nodiscard]] PackedVoxel voxelAt(IVec3 world) const noexcept;
    bool setVoxel(IVec3 world, PackedVoxel voxel) noexcept;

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

    BrickIndex takeFreeBrick() noexcept;
    void resetBrick(BrickIndex index, IVec3 brickCoord) noexcept;
    [[nodiscard]] BrickIndex findBrickForWrite(IVec3 brickCoord) const noexcept;
    [[nodiscard]] PackedVoxel voxelInBrick(BrickIndex index, IVec3 local) const noexcept;
    bool setVoxelInBrick(BrickIndex index, IVec3 local, PackedVoxel voxel) noexcept;

    std::size_t m_capacity{0};
    std::vector<u32> m_topGrid;
    std::vector<u32> m_pool;
    std::vector<u32> m_occupancy;
    std::vector<BrickHeader> m_headers;
    std::vector<BrickIndex> m_freeList;
    std::vector<PendingReveal> m_pendingReveals;
};

} // namespace ara
