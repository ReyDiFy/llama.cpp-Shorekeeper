#pragma once

#include <cstddef>
#include <cstdint>

// how a model buffer is backed, decided at the allocation site
enum class llama_model_buffer_kind {
    anon,   // host or device allocation that stays resident
    mapped, // ordinary file-backed host mapping, reclaimable
    lazy,   // lazy file-backed host mapping, reclaimable
    other,  // mapping that is pinned or not on the host, cannot be assumed reclaimable
};

// classify from the allocation path, not from the buffer name
inline llama_model_buffer_kind llama_model_buffer_kind_of(bool mapped, bool cpu_device, bool lazy, bool locked) {
    if (!mapped) {
        return llama_model_buffer_kind::anon;
    }
    if (!cpu_device || locked) {
        return llama_model_buffer_kind::other;
    }
    return lazy ? llama_model_buffer_kind::lazy : llama_model_buffer_kind::mapped;
}

// MoE bank memory accounting, in bytes
struct llama_moe_bank_memory {
    size_t anon    = 0; // model buffers that stay resident
    size_t mapped  = 0; // ordinary file-backed mappings, reclaimable
    size_t lazy    = 0; // lazy file-backed mappings, reclaimable
    size_t other   = 0; // mappings that cannot be assumed reclaimable
    size_t kv      = 0; // KV cache and recurrent state
    size_t compute = 0; // backend scheduler compute buffers
    size_t scratch = 0; // bank scratch
    size_t staging = 0; // bank staging
    size_t gpu     = 0; // device copy of the bank scratch for GPU prefill

    // bytes that must fit in RAM for the bank to be safe
    size_t fixed() const {
        return anon + other + kv + compute + scratch + staging + gpu;
    }
};

struct llama_moe_bank_budget {
    llama_moe_bank_memory mem;
    size_t  bank     = 0; // bank slots
    size_t  per_slot = 0; // bytes per slot per layer
    int32_t n_expert = 0;
    size_t  avail    = 0; // cgroup limit, user budget or MemAvailable
    size_t  margin   = 0;
    // avail is a hard limit (cgroup or user budget), so every byte counts against it.
    // MemAvailable already excludes the memory allocated so far, only the untouched
    // bank, scratch and staging pages are still to come.
    bool    avail_is_limit = true;

    size_t usable() const {
        return avail > margin ? avail - margin : 0;
    }
    // allocated with the bank, but not written yet when the preflight runs
    size_t pending() const {
        return bank + mem.scratch + mem.staging + mem.gpu;
    }
    size_t needed() const {
        return avail_is_limit ? mem.fixed() + bank : pending();
    }
    bool fits() const {
        return needed() <= usable();
    }
    // largest slot count that fits, 0 when even the fixed part does not
    int32_t select_slots() const {
        const size_t base = avail_is_limit ? mem.fixed() : mem.scratch + mem.staging + mem.gpu;
        if (per_slot == 0 || usable() <= base) {
            return 0;
        }
        const size_t n = (usable() - base)/per_slot;
        return (int32_t) (n < (size_t) n_expert ? n : (size_t) n_expert);
    }
};
