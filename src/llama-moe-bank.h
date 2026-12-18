#pragma once

#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>
#include <memory>

struct llama_model;
struct ggml_context;
struct ggml_tensor;

#ifdef LLAMA_MOE_BANK_TESTING
// true when LLAMA_MOE_BANK_TEST_MODE lists name, used by the init checks
bool llama_moe_bank_test_mode(const char * name);
#endif

// the expert weights of one MoE layer, as the graph reads them from the bank
struct llama_moe_bank_layer {
    bool active = false;
    // prefill of an offloaded layer reads a device copy of the scratch set
    bool gpu_prefill = false;
    ggml_tensor * up      = nullptr;
    ggml_tensor * gate    = nullptr;
    ggml_tensor * down    = nullptr;
    ggml_tensor * gate_up = nullptr;
    // I32 [n_expert_used, n_tokens], the bank or scratch slots of the selected experts
    ggml_tensor * slots   = nullptr;
};

// host bank of the experts of the MoE layers that are kept in the model files (moe_experts_ondisk)
// the fill runs in the scheduler eval callback, after the top-k tensor of a layer and before its expert matmuls:
// the selected experts are read from the files with the direct reader into the bank slots, then the graph
// reads them through the slot map of the layer. the bank holds n_slots experts per layer, a batch pass
// reads every selected expert into a shared scratch set instead of the bank
class llama_moe_bank {
public:
    // n_slots is the number of experts the bank holds per layer, clamped to the expert count of the model
    // n_scratch = expert slices per prefill scratch tensor, 0 picks the decode default (64)
    llama_moe_bank(const llama_model & model, int32_t n_slots, int32_t n_scratch = 0);
    ~llama_moe_bank();

    // called from build_moe_ffn: the tensors of the layer, or active = false if the bank does not cover it
    // registers selected_experts as the fill point of the layer for the current graph
    llama_moe_bank_layer build_layer(
            ggml_context * ctx0,
            int32_t il,
            int64_t n_tokens,
            ggml_tensor * up_exps,
            ggml_tensor * gate_exps,
            ggml_tensor * down_exps,
            ggml_tensor * gate_up_exps,
            ggml_tensor * selected_experts);

    // a new graph is being built, drop the fill points of the previous one
    void begin_graph();

    // allocate device copies of the scratch set for GPU prefill
    // throws when the allocation fails or a layer is assigned to another device
    void enable_gpu_prefill(ggml_backend_t backend, ggml_backend_buffer_type_t buft);
    bool gpu_prefill() const;

    bool is_target(const ggml_tensor * t) const;

    // the scheduler asks first, the user callback only gets the post call if it asked for the tensor
    void set_user_cb(const ggml_tensor * t, bool wants);
    bool user_cb(const ggml_tensor * t) const;

    // fill the slots of the layer of t, called after the top-k tensor was computed
    // returns false on any read error; the error stays set until the bank is destroyed
    bool fill(const ggml_tensor * t);

    bool has_error() const;
    const char * get_error() const;

    size_t bank_bytes()    const;
    size_t scratch_bytes() const;
    // bytes of the device copies of the scratch set, 0 when GPU prefill is off
    size_t gpu_bytes()     const;
    // bytes of all experts of one slot per layer, without the slot maps
    size_t expert_bytes_per_slot() const;
    // bytes of the direct-I/O staging of all readers
    size_t staging_bytes() const;
    int32_t n_slots() const;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

using llama_moe_bank_ptr = std::unique_ptr<llama_moe_bank>;
