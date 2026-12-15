/** @file @brief Route list operations for grouped expert batches. */
#pragma once

namespace tensor_expert_grouping {

enum : uint {
    full_slots = 16,
    tail_slots = 8
};

struct Record {
    ushort slots[full_slots];
    ushort expert;
    ushort live;
};
static_assert(sizeof(Record) == 36);

inline uint2 sizes(uint slots) {
    return uint2(slots / full_slots, (slots % full_slots + tail_slots - 1) / tail_slots);
}

template <typename Link>
inline uint count(uint first, uint end, const threadgroup Link* links) {
    uint slots = 0;
    for (uint slot = first; slot != end; slot = links[slot]) {
        ++slots;
    }
    return slots;
}

template <typename Slot, typename Link>
inline uint append(device Slot* output, const threadgroup Link* links, uint first, uint slots) {
    for (uint i = 0; i < slots; ++i) {
        output[i] = Slot(first);
        first = links[first];
    }
    return first;
}

} // namespace tensor_expert_grouping
