#include "llama-moe-bank.h"

#include "llama-impl.h"
#include "llama-model.h"
#include "llama-moe-expert-index.h"
#include "llama-moe-ssd-reader.h"

#include "ggml-cpp.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifdef LLAMA_MOE_BANK_TESTING
// fault injection for the bank test build: LLAMA_MOE_BANK_TEST_MODE is a comma separated mode list
enum {
    TEST_SKIP_FILL        = 1 << 0,
    TEST_SKIP_SLOT_UPDATE = 1 << 1,
    TEST_NO_INVALIDATE    = 1 << 2,
    TEST_EVICT_CURRENT    = 1 << 3,
    TEST_CORRUPT_BYTE     = 1 << 4,
    TEST_EIO              = 1 << 5,
    TEST_SHRINK_SCRATCH   = 1 << 6,
    TEST_GATE_UP_HALF     = 1 << 7,
    TEST_DUMP             = 1 << 8,
    TEST_STAGING_2MIB     = 1 << 9,
};

static int test_parse_mode(const char * s) {
    if (s == nullptr) {
        return 0;
    }
    int res = 0;
    const std::string all = s;
    size_t pos = 0;
    while (pos <= all.size()) {
        const size_t end = all.find(',', pos);
        const std::string name = all.substr(pos, end == std::string::npos ? std::string::npos : end - pos);
        if (name == "skip-fill")        { res |= TEST_SKIP_FILL; }
        else if (name == "skip-slot-update") { res |= TEST_SKIP_SLOT_UPDATE; }
        else if (name == "no-invalidate")    { res |= TEST_NO_INVALIDATE; }
        else if (name == "evict-current")    { res |= TEST_EVICT_CURRENT; }
        else if (name == "corrupt-byte")     { res |= TEST_CORRUPT_BYTE; }
        else if (name == "eio")              { res |= TEST_EIO; }
        else if (name == "shrink-scratch")   { res |= TEST_SHRINK_SCRATCH; }
        else if (name == "gate-up-half")     { res |= TEST_GATE_UP_HALF; }
        else if (name == "dump")             { res |= TEST_DUMP; }
        else if (name == "staging-2mib")     { res |= TEST_STAGING_2MIB; }
        else if (name == "allow-expert-override" ||
                 name == "allow-a12" ||
                 name == "allow-a14-lora" ||
                 name == "allow-a14-llama4" ||
                 name == "allow-a14-hdmd" ||
                 name == "no-mxfp4" ||
                 name == "no-preflight" ||
                 name == "pretend-a12" ||
                 name == "pretend-a14-llama4" ||
                 name == "pretend-a14-hdmd") {
            // read by the init checks in the loader and context
        }
        else if (!name.empty()) {
            LLAMA_LOG_ERROR("%s: unknown bank test mode '%s'\n", __func__, name.c_str());
            throw std::runtime_error("unknown MoE bank test mode");
        }
        if (end == std::string::npos) {
            break;
        }
        pos = end + 1;
    }
    return res;
}

bool llama_moe_bank_test_mode(const char * name) {
    if (name == nullptr) {
        return false;
    }
    const char * all = std::getenv("LLAMA_MOE_BANK_TEST_MODE");
    if (all == nullptr) {
        return false;
    }
    const std::string list = all;
    const std::string want = name;
    size_t pos = 0;
    while (pos <= list.size()) {
        const size_t end = list.find(',', pos);
        const std::string cur = list.substr(pos, end == std::string::npos ? std::string::npos : end - pos);
        if (cur == want) {
            return true;
        }
        if (end == std::string::npos) {
            break;
        }
        pos = end + 1;
    }
    return false;
}

static std::atomic<uint64_t> test_eio_count{0};
static bool test_corrupted = false;
#endif

namespace {

// the expert layouts the bank accepts: up+down, gate+up+down, gate_up+down
// design adapted from ggml-org/llama.cpp PR #25294 (Junchao Lyu, MIT),
// including the staging size: largest expert slab plus alignment slack
enum expert_layout {
    LAYOUT_NONE = 0,
    LAYOUT_SPLIT,
    LAYOUT_MERGED,
    LAYOUT_GATELESS,
    LAYOUT_INVALID,
};

// one bank or scratch tensor per (kind, type, shape), the layers share the scratch
// nb2 keeps a merged gate_up scratch apart from a split up one when the shapes coincide
struct scratch_key {
    int32_t kind;
    int32_t type;
    int64_t ne0;
    int64_t ne1;
    int64_t nb2;

    bool operator<(const scratch_key & o) const {
        if (kind != o.kind) { return kind < o.kind; }
        if (type != o.type) { return type < o.type; }
        if (ne0  != o.ne0)  { return ne0  < o.ne0; }
        if (ne1  != o.ne1)  { return ne1  < o.ne1; }
        return nb2 < o.nb2;
    }
};

struct read_task {
    uint16_t shard;
    uint64_t offs;
    size_t   size;
    void   * dst;
};

bool bank_type_ok(ggml_type type) {
#ifdef LLAMA_MOE_BANK_TESTING
    // mutation: remove MXFP4 from the table, the init must refuse it
    if (type == GGML_TYPE_MXFP4 && llama_moe_bank_test_mode("no-mxfp4")) {
        return false;
    }
#endif
    return type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q6_K || type == GGML_TYPE_MXFP4;
}

} // namespace

struct llama_moe_bank::impl {
    const llama_model & model;

    int32_t n_slots  = 0;
    int32_t n_layer  = 0;
    int32_t n_expert = 0;
    int32_t n_used   = 0;
    int32_t n_scratch = 0;
    int32_t n_active = 0;

    struct layer {
        ggml_tensor * src_up      = nullptr;
        ggml_tensor * src_gate    = nullptr;
        ggml_tensor * src_down    = nullptr;
        ggml_tensor * src_gate_up = nullptr;

        ggml_tensor * up      = nullptr;
        ggml_tensor * gate    = nullptr;
        ggml_tensor * down    = nullptr;
        ggml_tensor * gate_up = nullptr;

        ggml_tensor * scratch_up      = nullptr;
        ggml_tensor * scratch_gate    = nullptr;
        ggml_tensor * scratch_down    = nullptr;
        ggml_tensor * scratch_gate_up = nullptr;

        // device copies of the scratch set, GPU prefill only
        ggml_tensor * dev_up      = nullptr;
        ggml_tensor * dev_gate    = nullptr;
        ggml_tensor * dev_down    = nullptr;
        ggml_tensor * dev_gate_up = nullptr;

        ggml_tensor * slot_map = nullptr; // I32 [1, n_expert]

        std::vector<int32_t> slot_of;     // expert -> slot, -1 if not resident
        std::vector<int32_t> slot_expert; // slot -> expert, -1 if free
        std::vector<int64_t> stamp;       // slot -> last use
        int64_t clock    = 0;
        int32_t n_filled = 0;

        bool active() const { return slot_map != nullptr; }
    };

    static expert_layout get_layout(const layer & l) {
        const bool has_up      = l.src_up      != nullptr;
        const bool has_gate    = l.src_gate    != nullptr;
        const bool has_down    = l.src_down    != nullptr;
        const bool has_gate_up = l.src_gate_up != nullptr;

        if (!has_up && !has_gate && !has_down && !has_gate_up) {
            return LAYOUT_NONE;
        }
        if (has_down && has_gate_up && !has_up && !has_gate) {
            return LAYOUT_MERGED;
        }
        if (has_down && has_up && has_gate && !has_gate_up) {
            return LAYOUT_SPLIT;
        }
        if (has_down && has_up && !has_gate && !has_gate_up) {
            return LAYOUT_GATELESS;
        }
        return LAYOUT_INVALID;
    }

    struct target {
        int32_t il;
        int64_t n_tokens;
        bool    prefill;
        bool    gpu;
        const ggml_tensor * ids;
        bool    user_cb;
    };

    struct job {
        std::vector<read_task> tasks;
        std::atomic<size_t> next{0};
        size_t done = 0; // workers that finished, guarded by mutex
    };

    std::vector<layer> layers;
    std::map<scratch_key, ggml_tensor *> scratch;

    ggml_context_ptr buf_ctx;
    ggml_backend_buffer_ptr buf;

    // device copies of the scratch set, used by the prefill of the offloaded layers
    ggml_backend_t gpu_backend = nullptr;
    ggml_backend_dev_t gpu_dev  = nullptr;
    ggml_context_ptr gpu_ctx;
    ggml_backend_buffer_ptr gpu_buf;
    std::map<const ggml_tensor *, ggml_tensor *> gpu_scratch;

    std::vector<llama_moe_ssd::reader *> readers;

    std::vector<target> targets;

    static constexpr int n_workers = 4;

    std::vector<std::thread> workers;
    std::mutex mutex;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::unique_ptr<job> current;
    uint64_t generation = 0;
    bool stopping = false;
    std::mutex error_mutex;
    std::string worker_error;

    std::string error;

#ifdef LLAMA_MOE_BANK_TESTING
    int         test_mode      = 0;
    std::string test_dump_dir;
#endif

    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t evictions = 0;
    uint64_t bytes = 0;
    uint64_t decode_bytes = 0;
    uint64_t decode_fills = 0;
    uint64_t prefill_bytes = 0;
    uint64_t prefill_fills = 0;
    int64_t  fill_us = 0;

    impl(const llama_model & model, int32_t n_slots, int32_t n_scratch_req) : model(model) {
        if (!model.moe_experts_ondisk()) {
            throw std::runtime_error("the MoE bank needs moe_experts_ondisk, which keeps the expert weights in the model files");
        }
        if (model.no_alloc()) {
            throw std::runtime_error("the MoE bank is not supported with no_alloc");
        }
        if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
            throw std::runtime_error("the MoE bank is not supported with LLAMA_SPLIT_MODE_TENSOR");
        }

        n_layer   = (int32_t) model.layers.size();
        n_expert  = (int32_t) model.hparams.n_expert;
        n_used    = (int32_t) model.hparams.n_expert_used_max();

        if (n_expert < 1 || n_used < 1) {
            throw std::runtime_error("the MoE bank needs a model with routed experts");
        }
        if (n_slots < n_used) {
            throw std::runtime_error(format("the MoE bank needs at least n_expert_used = %d slots per layer, %d requested",
                    n_used, n_slots));
        }
        if (n_slots > n_expert) {
            LLAMA_LOG_INFO("%s: MoE bank: %d slots requested, clamped to the %d experts of the model\n",
                    __func__, n_slots, n_expert);
            n_slots = n_expert;
        }
        this->n_slots = n_slots;
        // the prefill scratch holds the distinct experts of one ubatch, decode needs no more than n_used
        n_scratch = std::min(n_expert, n_scratch_req > 0 ? n_scratch_req : 64);

#ifdef LLAMA_MOE_BANK_TESTING
        test_mode = test_parse_mode(std::getenv("LLAMA_MOE_BANK_TEST_MODE"));
        if (test_mode & TEST_SHRINK_SCRATCH) {
            n_scratch = std::min(n_expert, 4);
        }
        if (const char * dir = std::getenv("LLAMA_MOE_BANK_DUMP_DIR")) {
            test_dump_dir = dir;
        }
#endif

        const auto & index = model.expert_index();
        if (index.empty() || (int32_t) index.shards.empty()) {
            throw std::runtime_error("the MoE bank needs the expert index, but it is empty");
        }

        choose_layers();

        // metadata only, the buffer is allocated below
        ggml_init_params params = {
            /*.mem_size   =*/ (size_t) (n_active*5 + n_scratch*8 + 32)*ggml_tensor_overhead() + 4*1024*1024,
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        buf_ctx.reset(ggml_init(params));
        if (!buf_ctx) {
            throw std::runtime_error("failed to create the MoE bank context");
        }

        create_tensors();
        create_buffer();
        open_readers();
        start_workers();

        LLAMA_LOG_INFO("%s: MoE bank: %d slots per layer, %d of %d layers, %.2f MiB bank + %.2f MiB scratch\n",
                __func__, n_slots, n_active, n_layer, bank_bytes()/1024.0/1024.0, scratch_bytes()/1024.0/1024.0);
    }

    ~impl() {
        stop_workers();
#ifdef LLAMA_MOE_BANK_TESTING
        if (!test_dump_dir.empty()) {
            dump_slots();
        }
#endif
        for (auto * r : readers) {
            llama_moe_ssd::close(r);
        }
        readers.clear();
        gpu_buf.reset();
        gpu_ctx.reset();
        buf.reset();
        buf_ctx.reset();

        LLAMA_LOG_INFO("%s: MoE bank: %llu hits, %llu misses, %llu evictions, %.2f MiB read;"
                " decode %.2f MiB over %llu fills, prefill %.2f MiB over %llu fills, %.3f s in fill\n",
                __func__, (unsigned long long) hits, (unsigned long long) misses, (unsigned long long) evictions,
                bytes/1024.0/1024.0, decode_bytes/1024.0/1024.0, (unsigned long long) decode_fills,
                prefill_bytes/1024.0/1024.0, (unsigned long long) prefill_fills, fill_us/1e6);
    }

#ifdef LLAMA_MOE_BANK_TESTING
    void dump_slots() const {
        for (int32_t il = 0; il < n_layer; ++il) {
            const layer & l = layers[il];
            if (!l.active()) {
                continue;
            }
            char path[4096];
            std::snprintf(path, sizeof(path), "%s/bank_L%02d.bin", test_dump_dir.c_str(), il);
            FILE * f = std::fopen(path, "wb");
            if (f == nullptr) {
                LLAMA_LOG_ERROR("%s: cannot open %s\n", __func__, path);
                continue;
            }
            const char magic[8] = {'B','A','N','K','D','P','0','1'};
            std::fwrite(magic, 1, 8, f);
            std::fwrite(&il, sizeof(il), 1, f);
            std::fwrite(&n_slots, sizeof(n_slots), 1, f);
            std::fwrite(&n_expert, sizeof(n_expert), 1, f);
            const ggml_tensor * kinds[4] = { l.up, l.gate, l.down, l.gate_up };
            for (int32_t s = 0; s < n_slots; ++s) {
                if (l.slot_expert[s] < 0) {
                    continue;
                }
                for (int k = 0; k < 4; ++k) {
                    if (kinds[k] == nullptr) {
                        continue;
                    }
                    const int32_t expert = l.slot_expert[s];
                    const int64_t nbytes = (int64_t) kinds[k]->nb[2];
                    std::fwrite(&expert, sizeof(expert), 1, f);
                    std::fwrite(&k, sizeof(k), 1, f);
                    std::fwrite(&nbytes, sizeof(nbytes), 1, f);
                    std::fwrite((const char *) kinds[k]->data + (size_t) s*kinds[k]->nb[2], 1, (size_t) nbytes, f);
                }
            }
            std::fclose(f);
        }
    }
#endif

    static int32_t kind_of_src(const layer & l, const ggml_tensor * t) {
        if (t == l.src_up)      { return LLAMA_MOE_EXPERT_KIND_UP; }
        if (t == l.src_gate)    { return LLAMA_MOE_EXPERT_KIND_GATE; }
        if (t == l.src_down)    { return LLAMA_MOE_EXPERT_KIND_DOWN; }
        if (t == l.src_gate_up) { return LLAMA_MOE_EXPERT_KIND_GATE_UP; }
        return -1;
    }

    void choose_layers() {
        layers.resize(n_layer);
        for (int32_t il = 0; il < n_layer; ++il) {
            const auto & ml = model.layers[il];
            layer & l = layers[il];
            l.src_up      = ml.ffn_up_exps;
            l.src_gate    = ml.ffn_gate_exps;
            l.src_down    = ml.ffn_down_exps;
            l.src_gate_up = ml.ffn_gate_up_exps;

            const expert_layout layout = get_layout(l);
            if (layout == LAYOUT_NONE) {
                continue; // not a MoE layer
            }
            if (layout == LAYOUT_INVALID) {
                throw std::runtime_error(format("the MoE bank supports up+down, gate+up+down or gate_up+down experts, layer %d has another layout", il));
            }

            int n_ondisk = 0;
            int n_resident = 0;
            for (const ggml_tensor * t : { l.src_up, l.src_gate, l.src_down, l.src_gate_up }) {
                if (t == nullptr) {
                    continue;
                }
                if (t->data == nullptr) {
                    ++n_ondisk;
                } else {
                    ++n_resident;
                }
            }
            if (n_resident > 0 && n_ondisk > 0) {
                throw std::runtime_error(format("the MoE bank needs all expert tensors of layer %d in the files or none", il));
            }
            if (n_ondisk == 0) {
                continue; // resident experts, the bank does not duplicate them
            }

            for (const ggml_tensor * t : { l.src_up, l.src_gate, l.src_down, l.src_gate_up }) {
                if (t == nullptr) {
                    continue;
                }
                if (!bank_type_ok(t->type)) {
                    throw std::runtime_error(format("the MoE bank does not support %s experts ('%s')",
                            ggml_type_name(t->type), t->name));
                }
                if (t->ne[2] != n_expert || t->ne[3] != 1 || (int64_t) t->nb[2]*t->ne[2] != (int64_t) ggml_nbytes(t)) {
                    throw std::runtime_error(format("the MoE bank needs a contiguous 3D expert tensor, '%s' is not", t->name));
                }
                const int32_t kind = kind_of_src(l, t);
                for (int32_t e = 0; e < n_expert; ++e) {
                    const auto * entry = model.expert_index().find(il, kind, e);
                    if (entry == nullptr || (size_t) entry->nbytes != (size_t) t->nb[2]) {
                        throw std::runtime_error(format("the expert index entry of '%s' expert %d does not match the tensor",
                                t->name, e));
                    }
                }
            }
            ++n_active;
        }
    }

    ggml_tensor * make_scratch(ggml_context * ctx, ggml_tensor * src, int32_t kind) {
        if (src == nullptr) {
            return nullptr;
        }
        const scratch_key key = { kind, (int32_t) src->type, src->ne[0], src->ne[1], (int64_t) src->nb[2] };
        auto it = scratch.find(key);
        if (it != scratch.end()) {
            return it->second;
        }
        ggml_tensor * s = ggml_new_tensor_3d(ctx, src->type, src->ne[0], src->ne[1], n_scratch);
        ggml_format_name(s, "moe_bank.scratch.%s", src->name);
        scratch.emplace(key, s);
        return s;
    }

    void create_tensors() {
        ggml_context * ctx = buf_ctx.get();

        for (int32_t il = 0; il < n_layer; ++il) {
            layer & l = layers[il];
            const expert_layout layout = get_layout(l);
            if (layout == LAYOUT_NONE) {
                continue;
            }

            // resident experts are not duplicated, choose_layers skipped them
            bool any_resident = false;
            for (const ggml_tensor * t : { l.src_up, l.src_gate, l.src_down, l.src_gate_up }) {
                if (t != nullptr && t->data != nullptr) {
                    any_resident = true;
                    break;
                }
            }
            if (any_resident) {
                continue;
            }

            auto make_bank = [&](ggml_tensor * src, const char * tag) {
                ggml_tensor * bank = ggml_new_tensor_3d(ctx, src->type, src->ne[0], src->ne[1], n_slots);
                if (bank->nb[2] != src->nb[2] || bank->nb[1] != src->nb[1]) {
                    throw std::runtime_error(format("the MoE bank layout of '%s' does not match its source", src->name));
                }
                ggml_format_name(bank, "moe_bank.%s.%s", tag, src->name);
                return bank;
            };

            l.up      = l.src_up      ? make_bank(l.src_up,      "up")      : nullptr;
            l.gate    = l.src_gate    ? make_bank(l.src_gate,    "gate")    : nullptr;
            l.down    = make_bank(l.src_down, "down");
            l.gate_up = l.src_gate_up ? make_bank(l.src_gate_up, "gate_up") : nullptr;

            l.scratch_up      = make_scratch(ctx, l.src_up,   LLAMA_MOE_EXPERT_KIND_UP);
            l.scratch_gate    = make_scratch(ctx, l.src_gate, LLAMA_MOE_EXPERT_KIND_GATE);
            l.scratch_down    = make_scratch(ctx, l.src_down, LLAMA_MOE_EXPERT_KIND_DOWN);
            l.scratch_gate_up = make_scratch(ctx, l.src_gate_up, LLAMA_MOE_EXPERT_KIND_GATE_UP);

            l.slot_map = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, n_expert);
            ggml_format_name(l.slot_map, "moe_bank.slot_map-%d", il);

            l.slot_of.assign(n_expert, -1);
            l.slot_expert.assign(n_slots, -1);
            l.stamp.assign(n_slots, 0);
        }
    }

    void create_buffer() {
        if (n_active == 0) {
            throw std::runtime_error("the MoE bank found no layer with experts in the model files");
        }
        buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(buf_ctx.get(), ggml_backend_cpu_buffer_type()));
        if (!buf) {
            throw std::runtime_error("failed to allocate the MoE bank");
        }
        // a slot map read before its first fill must not point outside the bank
        for (layer & l : layers) {
            if (l.slot_map != nullptr) {
                std::memset(l.slot_map->data, 0, ggml_nbytes(l.slot_map));
            }
        }
    }

    ggml_tensor * mirror_of(ggml_tensor * src) const {
        if (src == nullptr) {
            return nullptr;
        }
        const auto it = gpu_scratch.find(src);
        return it == gpu_scratch.end() ? nullptr : it->second;
    }

    void enable_gpu_prefill(ggml_backend_t backend, ggml_backend_buffer_type_t buft) {
        if (gpu_backend != nullptr) {
            return;
        }
        if (backend == nullptr || buft == nullptr) {
            throw std::runtime_error("the MoE bank GPU prefill needs a GPU backend and buffer type");
        }
        const ggml_backend_dev_t dev = ggml_backend_get_device(backend);
        if (dev == nullptr) {
            throw std::runtime_error("the MoE bank GPU prefill backend has no device");
        }

        // the device scratch is shared by all layers, so they must all use this device
        int32_t n_gpu = 0;
        for (int32_t il = 0; il < n_layer; ++il) {
            if (!layers[il].active()) {
                continue;
            }
            const ggml_backend_dev_t layer_dev = model.dev_layer(il);
            if (layer_dev == nullptr || ggml_backend_dev_type(layer_dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
                continue;
            }
            if (layer_dev != dev) {
                throw std::runtime_error(format(
                        "the MoE bank GPU prefill supports one GPU, layer %d is on %s but the prefill backend is %s",
                        il, ggml_backend_dev_name(layer_dev), ggml_backend_dev_name(dev)));
            }
            ++n_gpu;
        }
        if (n_gpu == 0) {
            throw std::runtime_error("the MoE bank GPU prefill is enabled, but no on-disk expert layer is offloaded; raise -ngl");
        }

        ggml_init_params params = {
            /*.mem_size   =*/ (size_t) (scratch.size() + 16)*ggml_tensor_overhead() + 1024*1024,
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        gpu_ctx.reset(ggml_init(params));
        if (!gpu_ctx) {
            throw std::runtime_error("failed to create the MoE bank GPU prefill context");
        }
        for (const auto & [key, src] : scratch) {
            ggml_tensor * dst = ggml_dup_tensor(gpu_ctx.get(), src);
            ggml_format_name(dst, "moe_bank.gpu.%s", src->name);
            gpu_scratch.emplace(src, dst);
        }

        gpu_buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(gpu_ctx.get(), buft));
        if (!gpu_buf) {
            throw std::runtime_error(format(
                    "the MoE bank GPU prefill cannot allocate %.2f MiB of expert scratch on %s",
                    (double) scratch_bytes() / (1024.0*1024.0), ggml_backend_dev_name(dev)));
        }
        // the expert matmuls prefer the backend of their weight, as for resident weights
        ggml_backend_buffer_set_usage(gpu_buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        // the host bank also holds weights: without this the decode graph copies the expert tensors
        // to the CPU split as if they were activations
        ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        for (int32_t il = 0; il < n_layer; ++il) {
            layer & l = layers[il];
            if (!l.active()) {
                continue;
            }
            l.dev_up      = mirror_of(l.scratch_up);
            l.dev_gate    = mirror_of(l.scratch_gate);
            l.dev_down    = mirror_of(l.scratch_down);
            l.dev_gate_up = mirror_of(l.scratch_gate_up);
            if ((l.scratch_up      && !l.dev_up)      ||
                (l.scratch_gate    && !l.dev_gate)    ||
                (l.scratch_down    && !l.dev_down)    ||
                (l.scratch_gate_up && !l.dev_gate_up)) {
                throw std::runtime_error(format("the MoE bank GPU prefill has no device copy of the layer %d scratch", il));
            }
        }

        // fail here, not with an assert, when the backend cannot run the expert matmuls
        ggml_context * tmp = ggml_init({
            /*.mem_size   =*/ (size_t) (2*scratch.size() + 16)*ggml_tensor_overhead() + 1024*1024,
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        });
        if (!tmp) {
            throw std::runtime_error("failed to create the MoE bank GPU prefill check context");
        }
        for (const auto & [key, src] : scratch) {
            ggml_tensor * w   = mirror_of(src);
            ggml_tensor * as  = ggml_needs_scale(w->type) ? ggml_new_tensor_1d(tmp, GGML_TYPE_F32, 1) : nullptr;
            ggml_tensor * a   = ggml_new_tensor_3d(tmp, GGML_TYPE_F32, w->ne[0], 1, 8);
            ggml_tensor * ids = ggml_new_tensor_2d(tmp, GGML_TYPE_I32, n_used, 8);
            ggml_tensor * op  = ggml_mul_mat_id_ext(tmp, w, a, ids, as, nullptr);
            if (!ggml_backend_supports_op(backend, op)) {
                ggml_free(tmp);
                throw std::runtime_error(format(
                        "the MoE bank GPU prefill cannot run %s expert matmuls on %s",
                        ggml_type_name(src->type), ggml_backend_dev_name(dev)));
            }
        }
        ggml_free(tmp);

        gpu_backend = backend;
        gpu_dev     = dev;

        LLAMA_LOG_INFO("%s: MoE bank: GPU prefill scratch %.2f MiB on %s, %d expert layers offloaded\n",
                __func__, (double) gpu_bytes() / (1024.0*1024.0), ggml_backend_dev_name(dev), n_gpu);
    }

    void open_readers() {
        const size_t largest = largest_expert_bytes();
        llama_moe_ssd::config cfg;
        cfg.require_direct     = true;
        cfg.max_inflight_reads = n_workers;
        // one staging slot holds a whole expert slab; +2*4096 covers head skew
        // and tail rounding for a 4 KiB alignment; open() rounds the slot up to
        // the device alignment, and the read loop still chunks if the slot is smaller
        cfg.staging_bytes      = largest + 2*4096;
#ifdef LLAMA_MOE_BANK_TESTING
        if (test_mode & TEST_STAGING_2MIB) {
            cfg.staging_bytes = 2*1024*1024;
        }
#endif

        for (const auto & path : model.expert_index().shards) {
            llama_moe_ssd::reader * r = llama_moe_ssd::open(path.c_str(), cfg);
            if (r == nullptr) {
                const char * err = llama_moe_ssd::get_last_error();
                throw std::runtime_error(format("the MoE bank cannot open '%s' with direct I/O: %s",
                        path.c_str(), err != nullptr ? err : "unknown error"));
            }
            readers.push_back(r);
        }

        if (!readers.empty()) {
            const llama_moe_ssd::stats st = llama_moe_ssd::get_stats(readers.front());
            const size_t slot = st.staging_bytes_allocated / st.max_inflight_reads;
            LLAMA_LOG_INFO("%s: MoE bank: staging %.2f MiB per read, largest expert %.2f MiB, alignment %zu\n",
                    __func__, (double) slot / (1024.0*1024.0),
                    largest / (1024.0*1024.0), llama_moe_ssd::get_alignment(readers.front()));
            if (slot < largest) {
                for (auto * r : readers) {
                    llama_moe_ssd::close(r);
                }
                readers.clear();
#ifdef LLAMA_MOE_BANK_TESTING
                if (test_mode & TEST_STAGING_2MIB) {
                    throw std::runtime_error(format("test hook: staging-2mib is %zu bytes, smaller than the largest expert of %zu bytes (mutation)",
                            slot, largest));
                }
#endif
                throw std::runtime_error(format("the MoE bank staging is %zu bytes, smaller than the largest expert of %zu bytes",
                        slot, largest));
            }
        }
    }

    void start_workers() {
        workers.reserve(n_workers);
        for (int i = 0; i < n_workers; ++i) {
            workers.emplace_back([this]() { worker_main(); });
        }
    }

    void stop_workers() {
        if (workers.empty()) {
            return;
        }
        {
            std::lock_guard<std::mutex> lock(mutex);
            stopping = true;
        }
        cv_work.notify_all();
        for (auto & t : workers) {
            t.join();
        }
        workers.clear();
    }

    void worker_main() {
        uint64_t seen = 0;
        for (;;) {
            job * j = nullptr;
            {
                std::unique_lock<std::mutex> lock(mutex);
                cv_work.wait(lock, [&]() { return stopping || generation != seen; });
                if (stopping) {
                    return;
                }
                seen = generation;
                j = current.get();
            }

            for (;;) {
                const size_t i = j->next.fetch_add(1, std::memory_order_relaxed);
                if (i >= j->tasks.size()) {
                    break;
                }
                const read_task & task = j->tasks[i];
#ifdef LLAMA_MOE_BANK_TESTING
                if ((test_mode & TEST_EIO) && test_eio_count.fetch_add(1) >= 5) {
                    std::lock_guard<std::mutex> elk(error_mutex);
                    if (worker_error.empty()) {
                        worker_error = "injected EIO: simulated read failure";
                    }
                    continue;
                }
#endif
                const auto st = llama_moe_ssd::read(readers[task.shard], task.offs, task.size, task.dst);
                if (st != llama_moe_ssd::status::ok) {
                    std::lock_guard<std::mutex> elk(error_mutex);
                    if (worker_error.empty()) {
                        const char * msg = llama_moe_ssd::get_last_error();
                        worker_error = format("read of %zu bytes at offset %llu of shard %u failed: %s",
                                task.size, (unsigned long long) task.offs, (unsigned) task.shard,
                                msg != nullptr ? msg : "unknown error");
                    }
                }
            }

            {
                std::lock_guard<std::mutex> lock(mutex);
                if (++j->done == n_workers) {
                    cv_done.notify_one();
                }
            }
        }
    }

    // runs the read tasks of the current job and waits for all of them
    bool run_tasks(std::vector<read_task> && tasks) {
        if (tasks.empty()) {
            return true;
        }
        {
            std::lock_guard<std::mutex> lock(error_mutex);
            worker_error.clear();
        }

        auto j = std::make_unique<job>();
        j->tasks = std::move(tasks);

        {
            std::lock_guard<std::mutex> lock(mutex);
            current = std::move(j);
            ++generation;
        }
        cv_work.notify_all();

        {
            std::unique_lock<std::mutex> lock(mutex);
            cv_done.wait(lock, [&]() { return current->done == n_workers; });
        }

        std::string err;
        {
            std::lock_guard<std::mutex> lock(error_mutex);
            err = worker_error;
        }
        if (!err.empty()) {
            error = err;
            current.reset();
            return false;
        }
        for (const read_task & t : current->tasks) {
            bytes += t.size;
        }
        current.reset();
        return true;
    }

    static int32_t id_at(const ggml_tensor * t, int64_t rank, int64_t token) {
        return *(const int32_t *) ((const char *) t->data + token*t->nb[1] + rank*t->nb[0]);
    }

    // reads the selected experts of one token into the bank, keeping the resident ones
    bool plan_decode(int32_t il, const target & tg) {
        layer & l = layers[il];
        const int64_t n_tok = tg.ids->ne[1];
        const int64_t n_use = tg.ids->ne[0];
        if (n_tok != 1) {
            error = format("the decode fill of layer %d got %lld tokens", il, (long long) n_tok);
            return false;
        }
        if (n_use > n_slots) {
            error = format("layer %d selects %lld experts per token, the bank has %d slots", il, (long long) n_use, n_slots);
            return false;
        }

        std::vector<int32_t> uniq;
        uniq.reserve((size_t) n_use);
        for (int64_t p = 0; p < n_use; ++p) {
            const int32_t e = id_at(tg.ids, p, 0);
            if (e < 0 || e >= n_expert) {
                error = format("layer %d selects expert %d, outside [0, %d)", il, e, n_expert);
                return false;
            }
            if (std::find(uniq.begin(), uniq.end(), e) == uniq.end()) {
                uniq.push_back(e);
            }
        }
        if ((int32_t) uniq.size() > n_slots) {
            error = format("layer %d selects %d distinct experts, the bank has %d slots", il, (int) uniq.size(), n_slots);
            return false;
        }

        // hits keep their slots, misses take a free slot or the least recently used slot
        // that holds no expert of the current token
        std::vector<int32_t> slot_state = l.slot_expert;
        std::vector<char> taken(n_slots, 0);
        int32_t n_filled = l.n_filled;
        std::vector<read_task> tasks;

        for (const int32_t e : uniq) {
            const int32_t s = l.slot_of[e];
#ifdef LLAMA_MOE_BANK_TESTING
            const bool hit = s >= 0 && ((test_mode & TEST_NO_INVALIDATE) || slot_state[s] == e);
#else
            const bool hit = s >= 0 && slot_state[s] == e;
#endif
            if (hit) {
                l.stamp[s] = ++l.clock;
                ++hits;
                continue;
            }
            int32_t victim = -1;
            if (n_filled < n_slots) {
                victim = n_filled++;
            } else {
#ifdef LLAMA_MOE_BANK_TESTING
                if (test_mode & TEST_EVICT_CURRENT) {
                    error = format("layer %d: test would evict an expert of the current ubatch", il);
                    return false;
                }
#endif
                int64_t best = INT64_MAX;
                for (int32_t c = 0; c < n_slots; ++c) {
                    if (taken[c]) {
                        continue;
                    }
                    if (std::find(uniq.begin(), uniq.end(), slot_state[c]) != uniq.end()) {
                        continue;
                    }
                    if (best == INT64_MAX || l.stamp[c] < best) {
                        best = l.stamp[c];
                        victim = c;
                    }
                }
                if (victim < 0) {
                    error = format("layer %d has no slot to evict for expert %d", il, e);
                    return false;
                }
                ++evictions;
            }
            taken[victim] = 1;
            slot_state[victim] = e;
            l.stamp[victim] = ++l.clock;
            ++misses;

            const int32_t kinds[4] = {
                LLAMA_MOE_EXPERT_KIND_UP,
                LLAMA_MOE_EXPERT_KIND_GATE,
                LLAMA_MOE_EXPERT_KIND_DOWN,
                LLAMA_MOE_EXPERT_KIND_GATE_UP,
            };
            const ggml_tensor * dsts[4] = { l.up, l.gate, l.down, l.gate_up };
            for (int k = 0; k < 4; ++k) {
                if (dsts[k] == nullptr) {
                    continue;
                }
                const auto * entry = model.expert_index().find(il, kinds[k], e);
                if (entry == nullptr || (size_t) entry->nbytes != (size_t) dsts[k]->nb[2]) {
                    error = format("layer %d expert %d has no index entry", il, e);
                    return false;
                }
                size_t nbytes = (size_t) entry->nbytes;
#ifdef LLAMA_MOE_BANK_TESTING
                if ((test_mode & TEST_GATE_UP_HALF) && dsts[k] == l.gate_up) {
                    nbytes /= 2;
                }
#endif
                if (nbytes != (size_t) dsts[k]->nb[2]) {
                    error = format("layer %d expert %d: %s slot read is %zu of %zu bytes",
                            il, e, dsts[k]->name, nbytes, (size_t) dsts[k]->nb[2]);
                    return false;
                }
                tasks.push_back({ entry->shard, entry->offs, nbytes,
                        (char *) dsts[k]->data + (size_t) victim*dsts[k]->nb[2] });
            }
        }

        size_t n_read = 0;
        for (const read_task & t : tasks) {
            n_read += t.size;
        }
        if (!run_tasks(std::move(tasks))) {
            // some slots now hold undefined bytes, drop the whole layer
            l.slot_of.assign(n_expert, -1);
            l.slot_expert.assign(n_slots, -1);
            l.stamp.assign(n_slots, 0);
            l.n_filled = 0;
            std::memset(l.slot_map->data, 0, ggml_nbytes(l.slot_map));
            return false;
        }
        decode_bytes += n_read;
        ++decode_fills;

        // commit: the evicted experts lose their slots, the misses gain them
#ifdef LLAMA_MOE_BANK_TESTING
        const bool invalidate = (test_mode & TEST_NO_INVALIDATE) == 0;
#else
        const bool invalidate = true;
#endif
        if (invalidate) {
            for (int32_t s = 0; s < n_slots; ++s) {
                const int32_t old = l.slot_expert[s];
                if (old >= 0 && old != slot_state[s]) {
                    l.slot_of[old] = -1;
                }
            }
        }
        for (const int32_t e : uniq) {
            for (int32_t s = 0; s < n_slots; ++s) {
                if (slot_state[s] == e) {
                    l.slot_of[e] = s;
                    break;
                }
            }
        }
        l.slot_expert = slot_state;
        l.n_filled   = n_filled;

#ifdef LLAMA_MOE_BANK_TESTING
        // any layout has at least one slot tensor, corrupt the first one present
        ggml_tensor * corrupt = l.up ? l.up : (l.gate ? l.gate : (l.down ? l.down : l.gate_up));
        if ((test_mode & TEST_CORRUPT_BYTE) && !test_corrupted && il == 0 && corrupt != nullptr) {
            ((unsigned char *) corrupt->data)[0] ^= 0x5a;
            test_corrupted = true;
        }
#endif

        int32_t * sm = (int32_t *) l.slot_map->data;
#ifdef LLAMA_MOE_BANK_TESTING
        const bool skip_slot_update = (test_mode & TEST_SKIP_SLOT_UPDATE) != 0;
#else
        const bool skip_slot_update = false;
#endif
        if (!skip_slot_update) {
            for (int32_t e = 0; e < n_expert; ++e) {
                sm[e] = l.slot_of[e] >= 0 ? l.slot_of[e] : 0;
            }
        }

        // the graph reads the slots of all selected experts, they must all be resident now
        for (int64_t p = 0; p < n_use; ++p) {
            const int32_t e = id_at(tg.ids, p, 0);
            if (l.slot_of[e] < 0) {
                error = format("layer %d expert %d is not resident after the fill", il, e);
                return false;
            }
        }
        return true;
    }

    // reads every distinct expert of a batch into the shared scratch set
    bool plan_prefill(int32_t il, const target & tg) {
        layer & l = layers[il];
        const int64_t n_tok = tg.ids->ne[1];
        const int64_t n_use = tg.ids->ne[0];

        std::vector<int32_t> uniq;
        std::vector<int32_t> index_of(n_expert, -1);
        for (int64_t t = 0; t < n_tok; ++t) {
            for (int64_t p = 0; p < n_use; ++p) {
                const int32_t e = id_at(tg.ids, p, t);
                if (e < 0 || e >= n_expert) {
                    error = format("layer %d selects expert %d, outside [0, %d)", il, e, n_expert);
                    return false;
                }
                if (index_of[e] >= 0) {
                    continue;
                }
                if ((int32_t) uniq.size() == n_scratch) {
                    error = format("layer %d needs more than %d distinct experts for %lld tokens",
                            il, n_scratch, (long long) n_tok);
                    return false;
                }
                index_of[e] = (int32_t) uniq.size();
                uniq.push_back(e);
            }
        }

        const int32_t kinds[4] = {
            LLAMA_MOE_EXPERT_KIND_UP,
            LLAMA_MOE_EXPERT_KIND_GATE,
            LLAMA_MOE_EXPERT_KIND_DOWN,
            LLAMA_MOE_EXPERT_KIND_GATE_UP,
        };
        const ggml_tensor * dsts[4] = { l.scratch_up, l.scratch_gate, l.scratch_down, l.scratch_gate_up };
        std::vector<read_task> tasks;

        for (int32_t i = 0; i < (int32_t) uniq.size(); ++i) {
            for (int k = 0; k < 4; ++k) {
                if (dsts[k] == nullptr) {
                    continue;
                }
                const auto * entry = model.expert_index().find(il, kinds[k], uniq[i]);
                if (entry == nullptr || (size_t) entry->nbytes != (size_t) dsts[k]->nb[2]) {
                    error = format("layer %d expert %d has no index entry", il, uniq[i]);
                    return false;
                }
                tasks.push_back({ entry->shard, entry->offs, entry->nbytes,
                        (char *) dsts[k]->data + (size_t) i*dsts[k]->nb[2] });
            }
        }

        size_t n_read = 0;
        for (const read_task & t : tasks) {
            n_read += t.size;
        }
        if (!run_tasks(std::move(tasks))) {
            return false;
        }
        prefill_bytes += n_read;
        ++prefill_fills;

        // the graph of an offloaded layer reads the device copy of the scratch
        if (tg.gpu) {
            const size_t n = (size_t) uniq.size();
            // synchronous: the host scratch is reused by the next fill, so the copy must be done
            auto upload = [&](const ggml_tensor * src, ggml_tensor * dst) {
                if (src == nullptr || dst == nullptr) {
                    return;
                }
                ggml_backend_tensor_set(dst, src->data, 0, n * (size_t) src->nb[2]);
            };
            upload(l.scratch_up,      l.dev_up);
            upload(l.scratch_gate,    l.dev_gate);
            upload(l.scratch_down,    l.dev_down);
            upload(l.scratch_gate_up, l.dev_gate_up);
        }

        int32_t * sm = (int32_t *) l.slot_map->data;
#ifdef LLAMA_MOE_BANK_TESTING
        const bool skip_slot_update = (test_mode & TEST_SKIP_SLOT_UPDATE) != 0;
#else
        const bool skip_slot_update = false;
#endif
        if (!skip_slot_update) {
            for (int32_t e = 0; e < n_expert; ++e) {
                sm[e] = index_of[e] >= 0 ? index_of[e] : 0;
            }
        }
        return true;
    }

    bool fill(const target & tg) {
#ifdef LLAMA_MOE_BANK_TESTING
        if ((test_mode & TEST_SKIP_FILL) && tg.il == 0) {
            return true;
        }
#endif
        const int64_t t0 = ggml_time_us();
        const bool prefill = tg.prefill;
        const bool ok = prefill ? plan_prefill(tg.il, tg) : plan_decode(tg.il, tg);
        fill_us += ggml_time_us() - t0;

        if (!ok) {
            if (error.empty()) {
                error = "the MoE bank fill failed";
            }
            LLAMA_LOG_ERROR("%s: layer %d: %s\n", __func__, tg.il, error.c_str());
            return false;
        }
        return true;
    }

    size_t bank_bytes() const {
        size_t res = 0;
        for (const layer & l : layers) {
            for (const ggml_tensor * t : { l.up, l.gate, l.down, l.gate_up, l.slot_map }) {
                if (t != nullptr) {
                    res += ggml_nbytes(t);
                }
            }
        }
        return res;
    }

    size_t scratch_bytes() const {
        size_t res = 0;
        for (const auto & [key, t] : scratch) {
            res += ggml_nbytes(t);
        }
        return res;
    }

    size_t gpu_bytes() const {
        return gpu_buf ? ggml_backend_buffer_get_size(gpu_buf.get()) : 0;
    }

    size_t expert_bytes_per_slot() const {
        size_t res = 0;
        for (const layer & l : layers) {
            for (const ggml_tensor * t : { l.up, l.gate, l.down, l.gate_up }) {
                if (t != nullptr) {
                    res += ggml_nbytes(t);
                }
            }
        }
        return n_slots > 0 ? res/n_slots : 0;
    }

    size_t staging_bytes() const {
        return (size_t) n_workers * (largest_expert_bytes() + 2*4096);
    }

    size_t largest_expert_bytes() const {
        size_t res = 0;
        for (const auto & e : model.expert_index().entries) {
            res = std::max<size_t>(res, e.nbytes);
        }
        return res;
    }
};

llama_moe_bank::llama_moe_bank(const llama_model & model, int32_t n_slots, int32_t n_scratch) :
    pimpl(new impl(model, n_slots, n_scratch)) {
}

llama_moe_bank::~llama_moe_bank() = default;

llama_moe_bank_layer llama_moe_bank::build_layer(
        ggml_context * ctx0,
        int32_t il,
        int64_t n_tokens,
        ggml_tensor * up_exps,
        ggml_tensor * gate_exps,
        ggml_tensor * down_exps,
        ggml_tensor * gate_up_exps,
        ggml_tensor * selected_experts) {
    llama_moe_bank_layer res;

    if (il < 0 || il >= (int32_t) pimpl->layers.size()) {
        return res;
    }
    impl::layer & l = pimpl->layers[il];
    if (!l.active() ||
        l.src_up      != up_exps ||
        l.src_gate    != gate_exps ||
        l.src_down    != down_exps ||
        l.src_gate_up != gate_up_exps) {
        return res;
    }
    if (selected_experts == nullptr) {
        throw std::runtime_error(format("the MoE bank needs the selected experts of layer %d", il));
    }
    if (selected_experts->type != GGML_TYPE_I32) {
        throw std::runtime_error("the MoE bank needs I32 expert ids");
    }

    const bool prefill = n_tokens > 1;
    const bool gpu = prefill && pimpl->gpu_backend != nullptr && pimpl->gpu_dev == pimpl->model.dev_layer(il);

    // the last layer is cropped to the output tokens, so a ubatch without outputs
    // keeps zero tokens here; the expert matmuls are empty and need no fill
    if (n_tokens > 0) {
        pimpl->targets.push_back({ il, n_tokens, prefill, gpu, selected_experts, false });
    }

    ggml_tensor * ids = selected_experts;
    if (!ggml_is_contiguous(ids)) {
        ids = ggml_cont(ctx0, ids);
    }
    ids = ggml_reshape_1d(ctx0, ids, ggml_nelements(ids));

    ggml_tensor * slots = ggml_get_rows(ctx0, l.slot_map, ids); // [1, n_expert_used*n_tokens]
    slots = ggml_reshape_2d(ctx0, slots, selected_experts->ne[0], selected_experts->ne[1]);

    res.active  = true;
    res.gpu_prefill = gpu;
    // prefill uses the shared scratch set (or its device copy), decode keeps the per-layer LRU bank
    res.up      = gpu ? l.dev_up      : prefill ? l.scratch_up      : l.up;
    res.gate    = gpu ? l.dev_gate    : prefill ? l.scratch_gate    : l.gate;
    res.down    = gpu ? l.dev_down    : prefill ? l.scratch_down    : l.down;
    res.gate_up = gpu ? l.dev_gate_up : prefill ? l.scratch_gate_up : l.gate_up;
    res.slots   = slots;
    return res;
}

void llama_moe_bank::begin_graph() {
    pimpl->targets.clear();
}

void llama_moe_bank::enable_gpu_prefill(ggml_backend_t backend, ggml_backend_buffer_type_t buft) {
    pimpl->enable_gpu_prefill(backend, buft);
}

bool llama_moe_bank::gpu_prefill() const {
    return pimpl->gpu_backend != nullptr;
}

bool llama_moe_bank::is_target(const ggml_tensor * t) const {
    for (const impl::target & tg : pimpl->targets) {
        if (tg.ids == t) {
            return true;
        }
    }
    return false;
}

void llama_moe_bank::set_user_cb(const ggml_tensor * t, bool wants) {
    for (impl::target & tg : pimpl->targets) {
        if (tg.ids == t) {
            tg.user_cb = wants;
        }
    }
}

bool llama_moe_bank::user_cb(const ggml_tensor * t) const {
    for (const impl::target & tg : pimpl->targets) {
        if (tg.ids == t) {
            return tg.user_cb;
        }
    }
    return false;
}

bool llama_moe_bank::fill(const ggml_tensor * t) {
    if (!pimpl->error.empty()) {
        return false;
    }
    for (const impl::target & tg : pimpl->targets) {
        if (tg.ids == t) {
            return pimpl->fill(tg);
        }
    }
    return true;
}

bool llama_moe_bank::has_error() const {
    return !pimpl->error.empty();
}

const char * llama_moe_bank::get_error() const {
    return pimpl->error.empty() ? nullptr : pimpl->error.c_str();
}

size_t llama_moe_bank::bank_bytes() const {
    return pimpl->bank_bytes();
}

size_t llama_moe_bank::scratch_bytes() const {
    return pimpl->scratch_bytes();
}

size_t llama_moe_bank::gpu_bytes() const {
    return pimpl->gpu_bytes();
}

size_t llama_moe_bank::expert_bytes_per_slot() const {
    return pimpl->expert_bytes_per_slot();
}

size_t llama_moe_bank::staging_bytes() const {
    return pimpl->staging_bytes();
}

int32_t llama_moe_bank::n_slots() const {
    return pimpl->n_slots;
}
