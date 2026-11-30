// ara-engine: world journal encoding and replay (CPU only, no filesystem)

#include "world/Journal.h"

#include "world/Edits.h"
#include "world/Terrain.h"

#include <cstring>

namespace ara {
namespace {

constexpr u32 kCrc32Polynomial = 0xEDB88320u;

u32 crc32(std::span<const u8> bytes) noexcept {
    u32 crc = 0xFFFFFFFFu;
    for (const u8 byte : bytes) {
        crc ^= byte;
        for (u32 bit = 0; bit < 8; ++bit) {
            const u32 mask = 0u - (crc & 1u);
            crc = (crc >> 1) ^ (kCrc32Polynomial & mask);
        }
    }
    return ~crc;
}

void putU16(std::vector<u8> &out, u16 value) {
    out.push_back(static_cast<u8>(value & 0xFFu));
    out.push_back(static_cast<u8>((value >> 8) & 0xFFu));
}

void putU32(std::vector<u8> &out, u32 value) {
    for (u32 shift = 0; shift < 32; shift += 8) {
        out.push_back(static_cast<u8>((value >> shift) & 0xFFu));
    }
}

void putU64(std::vector<u8> &out, u64 value) {
    for (u32 shift = 0; shift < 64; shift += 8) {
        out.push_back(static_cast<u8>((value >> shift) & 0xFFu));
    }
}

u16 getU16(std::span<const u8> bytes, std::size_t &pos) noexcept {
    const u16 value = static_cast<u16>(bytes[pos]) | static_cast<u16>(bytes[pos + 1]) << 8;
    pos += 2;
    return value;
}

u32 getU32(std::span<const u8> bytes, std::size_t &pos) noexcept {
    u32 value = 0;
    for (u32 shift = 0; shift < 32; shift += 8) {
        value |= static_cast<u32>(bytes[pos++]) << shift;
    }
    return value;
}

u64 getU64(std::span<const u8> bytes, std::size_t &pos) noexcept {
    u64 value = 0;
    for (u32 shift = 0; shift < 64; shift += 8) {
        value |= static_cast<u64>(bytes[pos++]) << shift;
    }
    return value;
}

bool inRecordRange(i64 value) noexcept {
    return value >= -kMaxWorldCoord && value < kMaxWorldCoord;
}

struct DiscardSink final : JournalSink {
    Result<void> append(std::span<const JournalRecord>) override { return {}; }
    Result<void> sync() override { return {}; }
};

} // namespace

Result<std::vector<u8>> encodeJournalBatch(std::span<const JournalRecord> records) {
    if (records.empty() || records.size() > 0xFFFFFFFFu) {
        return std::unexpected(ErrorCode::InvalidArgument);
    }
    const u64 seq = records.front().seq;
    if (seq == 0) {
        return std::unexpected(ErrorCode::InvalidArgument);
    }

    std::vector<u8> payload;
    payload.reserve(records.size() * kJournalRecordBytes);
    for (const JournalRecord &record : records) {
        if (record.seq != seq || !inRecordRange(record.x) || !inRecordRange(record.y) ||
            !inRecordRange(record.z)) {
            return std::unexpected(ErrorCode::InvalidArgument);
        }
        putU64(payload, static_cast<u64>(record.x));
        putU64(payload, static_cast<u64>(record.y));
        putU64(payload, static_cast<u64>(record.z));
        putU16(payload, record.voxel);
        putU16(payload, 0); // pad
    }

    std::vector<u8> out;
    out.reserve(kJournalHeaderBytes + payload.size());
    putU32(out, kJournalMagic);
    putU16(out, kJournalVersion);
    putU16(out, 0); // flags
    putU64(out, seq);
    putU32(out, static_cast<u32>(records.size()));
    putU32(out, crc32(payload));
    out.insert(out.end(), payload.begin(), payload.end());
    return out;
}

Result<std::vector<JournalRecord>> decodeJournalBatch(std::span<const u8> bytes) {
    if (bytes.size() < kJournalHeaderBytes) {
        return std::unexpected(ErrorCode::OutOfRange);
    }
    std::size_t pos = 0;
    if (getU32(bytes, pos) != kJournalMagic || getU16(bytes, pos) != kJournalVersion ||
        getU16(bytes, pos) != 0) {
        return std::unexpected(ErrorCode::OutOfRange);
    }
    const u64 seq = getU64(bytes, pos);
    const u32 count = getU32(bytes, pos);
    const u32 checksum = getU32(bytes, pos);
    if (seq == 0) {
        return std::unexpected(ErrorCode::OutOfRange);
    }
    const std::size_t payloadBytes = bytes.size() - kJournalHeaderBytes;
    if (count > payloadBytes / kJournalRecordBytes ||
        payloadBytes != static_cast<std::size_t>(count) * kJournalRecordBytes) {
        return std::unexpected(ErrorCode::OutOfRange);
    }
    const std::span<const u8> payload = bytes.subspan(kJournalHeaderBytes);
    if (crc32(payload) != checksum) {
        return std::unexpected(ErrorCode::OutOfRange);
    }

    std::vector<JournalRecord> records;
    records.reserve(count);
    pos = kJournalHeaderBytes;
    for (u32 i = 0; i < count; ++i) {
        JournalRecord record;
        record.x = static_cast<i64>(getU64(bytes, pos));
        record.y = static_cast<i64>(getU64(bytes, pos));
        record.z = static_cast<i64>(getU64(bytes, pos));
        record.voxel = getU16(bytes, pos);
        if (getU16(bytes, pos) != 0) { // pad must be zero
            return std::unexpected(ErrorCode::OutOfRange);
        }
        record.seq = seq;
        if (!inRecordRange(record.x) || !inRecordRange(record.y) || !inRecordRange(record.z)) {
            return std::unexpected(ErrorCode::OutOfRange);
        }
        records.push_back(record);
    }
    return records;
}

Result<void> replayJournal(BrickMap &map, u32 seed, i32 radiusBricks,
                           std::span<const JournalRecord> records) {
    if (auto generated = generateTerrain(map, {seed, radiusBricks}); !generated) {
        return std::unexpected(generated.error());
    }

    DiscardSink discard; // replay must not journal itself
    Edits edits(map, &discard);
    std::vector<VoxelEdit> batch;
    u64 expectedSeq = 1;
    std::size_t index = 0;
    while (index < records.size()) {
        const u64 seq = records[index].seq;
        if (seq != expectedSeq) {
            return std::unexpected(ErrorCode::OutOfRange);
        }
        batch.clear();
        while (index < records.size() && records[index].seq == seq) {
            const JournalRecord &record = records[index];
            if (!inRecordRange(record.x) || !inRecordRange(record.y) || !inRecordRange(record.z)) {
                return std::unexpected(ErrorCode::OutOfRange);
            }
            batch.push_back(VoxelEdit{record.x, record.y, record.z, record.voxel});
            ++index;
        }
        if (auto applied = edits.apply(batch, EditOrigin::Edit); !applied) {
            return applied;
        }
        ++expectedSeq;
    }
    return {};
}

} // namespace ara
