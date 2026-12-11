#pragma once

#include "llama.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

// kinds of the per-expert FFN weight tensors that can be kept on disk
enum llama_moe_expert_kind : int32_t {
    LLAMA_MOE_EXPERT_KIND_GATE    = 0,
    LLAMA_MOE_EXPERT_KIND_UP      = 1,
    LLAMA_MOE_EXPERT_KIND_DOWN    = 2,
    LLAMA_MOE_EXPERT_KIND_GATE_UP = 3,
};

// expert index: one entry per (layer, kind, expert), byte offsets taken from the GGUF tensor info
struct llama_moe_expert_index {
    std::vector<llama_moe_expert_entry> entries;
    std::vector<std::string> shards; // file paths, same order as llama_model_loader::files
    uint64_t total_bytes = 0;
    int32_t  n_expert    = 0;
    int32_t  n_layer     = 0;

    bool empty() const {
        return entries.empty();
    }

    const llama_moe_expert_entry * find(int32_t layer, int32_t kind, int32_t expert) const;

    // sorted, merged byte ranges of the entries that live in shard 'shard'
    std::vector<std::pair<size_t, size_t>> ranges_for(uint16_t shard) const;
};
