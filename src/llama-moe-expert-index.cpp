#include "llama-moe-expert-index.h"

#include <algorithm>

const llama_moe_expert_entry * llama_moe_expert_index::find(int32_t layer, int32_t kind, int32_t expert) const {
    const auto it = std::lower_bound(entries.begin(), entries.end(), llama_moe_expert_entry{0, 0, 0, layer, kind, expert},
            [](const llama_moe_expert_entry & a, const llama_moe_expert_entry & b) {
                if (a.layer  != b.layer)  { return a.layer  < b.layer; }
                if (a.kind   != b.kind)   { return a.kind   < b.kind; }
                return a.expert < b.expert;
            });
    if (it == entries.end() || it->layer != layer || it->kind != kind || it->expert != expert) {
        return nullptr;
    }
    return &*it;
}

std::vector<std::pair<size_t, size_t>> llama_moe_expert_index::ranges_for(uint16_t shard) const {
    std::vector<std::pair<size_t, size_t>> res;
    for (const auto & e : entries) {
        if (e.shard == shard) {
            res.emplace_back(e.offs, e.offs + e.nbytes);
        }
    }
    std::sort(res.begin(), res.end());

    std::vector<std::pair<size_t, size_t>> merged;
    for (const auto & r : res) {
        if (!merged.empty() && r.first <= merged.back().second) {
            merged.back().second = std::max(merged.back().second, r.second);
        } else {
            merged.push_back(r);
        }
    }
    return merged;
}
