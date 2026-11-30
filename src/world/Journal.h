#pragma once
// ara-engine: world journal (WAL) format and sink interface — CPU only, no IO
//
// The journal is the durable half of "world = seed + journal": every
// Origin::Edit batch is written ahead of the mutation and can be replayed over
// the generated seed to rebuild the same world. src/world/ only declares the
// format and an abstract sink; the file implementation lives in src/platform/
// (next slice), so ara-world keeps linking only ara-core and never touches the
// filesystem.
//
// Block layout, little-endian:
//   magic   u32  "ARA1" (0x31415241 little-endian: bytes 41 52 41 31)
//   version u16  1
//   flags   u16  0
//   seq     u64  starts at 1, strictly +1 per block
//   count   u32  records in the payload
//   crc32   u32  CRC-32 (IEEE) of the payload
//   payload count × 28 B: { i64 x, i64 y, i64 z, u16 voxel, u16 pad = 0 }

#include "core/Error.h"
#include "world/BrickMap.h"

#include <span>
#include <vector>

namespace ara {

// One voxel edit in world coordinates. `seq` is the sequence of the journal
// block it belongs to: every record passed to one JournalSink::append() shares
// it, and Edits increments it per Origin::Edit batch.
struct JournalRecord {
    i64 x{0};
    i64 y{0};
    i64 z{0};
    u16 voxel{0};
    u64 seq{0};
};

// Where the journal goes. Abstract on purpose: tests use an in-memory sink, the
// next slice adds the file sink in src/platform/.
//
// Contract: one append() writes exactly one block and it becomes visible to a
// reader only once sync() succeeds. If sync() fails the block must not be
// exposed (the file sink will write it aside and publish it only after the
// flush), so an apply that returns an error never leaves a record of an edit
// that did not happen.
class JournalSink {
  public:
    JournalSink() = default;
    JournalSink(const JournalSink &) = delete;
    JournalSink &operator=(const JournalSink &) = delete;
    virtual ~JournalSink() = default;

    // Write one block (all records share a seq). Must not be called empty.
    virtual Result<void> append(std::span<const JournalRecord> records) = 0;
    // Flush the block to durable storage.
    virtual Result<void> sync() = 0;
};

inline constexpr u32 kJournalMagic = 0x31415241u; // little-endian bytes "ARA1"
inline constexpr u16 kJournalVersion = 1;
inline constexpr std::size_t kJournalHeaderBytes = 24;
inline constexpr std::size_t kJournalRecordBytes = 28; // 3 × i64 + u16 + pad u16

// Serialize one block. Rejects an empty batch, more than 2^32-1 records, a mixed
// seq or coordinates outside the edit range.
Result<std::vector<u8>> encodeJournalBatch(std::span<const JournalRecord> records);

// Decode exactly one block (header + its payload). Rejects a short buffer,
// bad magic/version/flags, a length mismatch, a CRC mismatch and an invalid
// record range.
Result<std::vector<JournalRecord>> decodeJournalBatch(std::span<const u8> bytes);

// Rebuild the world as `generateTerrain(seed)` and then the journal records in
// strictly increasing block order (starting at 1). A gap, a repeat or a block
// out of order fails closed (ErrorCode::OutOfRange).
//
// The destination map must be empty: the replay generates the seed into it
// first, and generating into a map that already holds bricks fails with
// WorldDoesNotFit. Call it on a fresh BrickMap (or release everything first).
Result<void> replayJournal(BrickMap &map, u32 seed, i32 radiusBricks,
                           std::span<const JournalRecord> records);

} // namespace ara
