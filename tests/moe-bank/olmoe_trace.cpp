// olmoe_trace.cpp - routing trace harness for OLMoE using the public eval callback.
//
// Does not modify llama.cpp. Reads prompts from a manifest directory:
//   <prompts>/manifest.tsv  lines: split<TAB>id<TAB>file
// and writes a binary trace plus a text manifest.
//
// Usage:
//   olmoe_trace --model M --prompts DIR --out PREFIX --mode trace [options]
//   olmoe_trace --model M --mode dump-nodes
//   olmoe_trace --model M --mode export-router --out PREFIX
//   olmoe_trace --model M --prompts DIR --out PREFIX --mode logits --hook on|off
//
// Trace record layout (little endian, 4400 bytes):
//   u32 prompt, u32 token, u16 layer, u8 phase, u8 pad, u16 n_ubatch, u16 pad2,
//   i32 topk[8], f32 logits[64], u16 hidden[2048] (IEEE half)

#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/types.h>
#include <vector>
#include <map>

#if defined(__linux__)
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/resource.h>
#include <unistd.h>
#include <fcntl.h>
#endif

static const uint32_t TRACE_VERSION = 1;
static const int MAX_EXPERT = 64;
static const int MAX_USED   = 8;
static const int MAX_EMBD   = 2048;

// records the highest load progress; with on-disk experts excluded from size_data it reaches 1.0
static float g_progress_max = -1.0f;
static bool progress_cb(float progress, void *) {
    if (progress > g_progress_max) {
        g_progress_max = progress;
    }
    return true;
}

struct prompt_t {
    std::string split;
    std::string id;
    std::string file;
    std::string text;
};

struct pending_t {
    bool have_topk = false;
    bool have_logits = false;
    bool have_hidden = false;
    int32_t topk[MAX_USED];
    float   logits[MAX_EXPERT];
    uint16_t hidden[MAX_EMBD];
};

struct trace_ctx {
    FILE * out = nullptr;
    bool hook_on = true;
    bool capture = true;
    bool topk_only = false;
    bool print_text = false;
    bool dump_nodes = false;
    bool all_outputs = true;
    bool failed = false;
    std::string err;

    int n_layer = 0;
    int n_expert = 0;
    int n_used = 0;
    int n_embd = 0;

    uint32_t prompt_idx = 0;
    uint32_t token_base = 0;
    uint32_t expected_n = 0;
    uint8_t phase = 0;
    std::vector<pending_t> pending;
    uint64_t records = 0;

    llama_context * ctx = nullptr;
    FILE * final_out = nullptr;
    int n_vocab = 0;
};

static bool read_file(const std::string & path, std::string & out) {
    FILE * f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    std::fseek(f, 0, SEEK_END);
    const long n = std::ftell(f);
    if (n < 0) { std::fclose(f); return false; }
    std::fseek(f, 0, SEEK_SET);
    out.resize((size_t) n);
    const size_t got = std::fread(out.data(), 1, out.size(), f);
    std::fclose(f);
    return got == out.size();
}

static bool load_manifest(const std::string & dir, std::vector<prompt_t> & prompts, std::string & err) {
    std::string mf = dir + "/manifest.tsv";
    FILE * f = std::fopen(mf.c_str(), "rb");
    if (!f) { err = "cannot open " + mf; return false; }
    char line[4096];
    while (std::fgets(line, sizeof(line), f)) {
        std::string s(line);
        while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
        if (s.empty() || s[0] == '#') continue;
        const size_t t1 = s.find('\t');
        const size_t t2 = t1 == std::string::npos ? std::string::npos : s.find('\t', t1 + 1);
        if (t1 == std::string::npos || t2 == std::string::npos) {
            err = "bad manifest line: " + s;
            std::fclose(f);
            return false;
        }
        prompt_t p;
        p.split = s.substr(0, t1);
        p.id    = s.substr(t1 + 1, t2 - t1 - 1);
        p.file  = s.substr(t2 + 1);
        if (!read_file(dir + "/" + p.file, p.text)) {
            err = "cannot read prompt file " + p.file;
            std::fclose(f);
            return false;
        }
        prompts.push_back(std::move(p));
    }
    std::fclose(f);
    if (prompts.empty()) { err = "empty manifest"; return false; }
    return true;
}

static bool parse_layer(const char * name, const char * prefix, int & layer) {
    const size_t n = std::strlen(prefix);
    if (std::strncmp(name, prefix, n) != 0) return false;
    const char * p = name + n;
    if (*p != '-') return false;
    char * end = nullptr;
    const long v = std::strtol(p + 1, &end, 10);
    if (end == p + 1 || *end != '\0' || v < 0) return false;
    layer = (int) v;
    return true;
}

static const void * tensor_bytes(ggml_tensor * t, std::vector<uint8_t> & tmp) {
    if (t->data && (!t->buffer || ggml_backend_buffer_is_host(t->buffer))) {
        return t->data;
    }
    tmp.resize(ggml_nbytes(t));
    ggml_backend_tensor_get(t, tmp.data(), 0, tmp.size());
    return tmp.data();
}

static bool trace_cb(ggml_tensor * t, bool ask, void * ud) {
    trace_ctx * c = (trace_ctx *) ud;

    if (c->dump_nodes) {
        if (ask) {
            std::printf("NODE %s ne=(%lld,%lld,%lld,%lld) type=%s\n", t->name,
                        (long long) t->ne[0], (long long) t->ne[1],
                        (long long) t->ne[2], (long long) t->ne[3],
                        ggml_type_name(t->type));
            return false; // names only, do not fetch data
        }
        return true;
    }

    if (!c->hook_on) return false;

    int layer = -1;
    int kind = 0; // 1 topk, 2 logits, 3 hidden
    if (parse_layer(t->name, "ffn_moe_topk", layer)) {
        kind = 1;
    } else if (parse_layer(t->name, "ffn_moe_logits", layer)) {
        kind = 2;
    } else if (parse_layer(t->name, "ffn_norm", layer)) {
        kind = 3;
    }

    if (ask) {
        return kind != 0 && layer >= 0 && layer < c->n_layer && (!c->topk_only || kind == 1);
    }

    if (kind == 0 || layer < 0 || layer >= c->n_layer) return true;
    if (c->topk_only && kind != 1) return true;
    if (!c->capture) return true;

    const int64_t nt = t->ne[1];
    int64_t row_offset = 0;
    if (nt != (int64_t) c->expected_n) {
        // The last layer is cropped to the output token(s). In logits mode only
        // the last token is requested, so accept a single row there.
        if (layer == c->n_layer - 1 && nt == 1) {
            row_offset = (int64_t) c->expected_n - 1;
        } else {
            c->failed = true;
            c->err = "unexpected n_tokens for " + std::string(t->name) + ": " + std::to_string(nt)
                   + " != " + std::to_string(c->expected_n) + " (ubatch split?)";
            return false;
        }
    }

    std::vector<uint8_t> tmp;
    const uint8_t * data = (const uint8_t *) tensor_bytes(t, tmp);

    // Read with tensor strides. ffn_moe_topk is a view of the full argsort
    // output, so its row stride is larger than n_used * sizeof(int32_t).
    if (kind == 1) {
        if (t->type != GGML_TYPE_I32 || t->ne[0] != c->n_used || t->nb[0] != sizeof(int32_t)) {
            c->failed = true;
            c->err = "bad topk tensor " + std::string(t->name);
            return false;
        }
        for (int64_t j = 0; j < nt; ++j) {
            pending_t & p = c->pending[(row_offset + j) * c->n_layer + layer];
            for (int k = 0; k < c->n_used; ++k) {
                std::memcpy(p.topk + k, data + j * t->nb[1] + k * t->nb[0], sizeof(int32_t));
            }
            p.have_topk = true;
        }
    } else if (kind == 2) {
        if (t->type != GGML_TYPE_F32 || t->ne[0] != c->n_expert || t->nb[0] != sizeof(float)) {
            c->failed = true;
            c->err = "bad logits tensor " + std::string(t->name);
            return false;
        }
        for (int64_t j = 0; j < nt; ++j) {
            pending_t & p = c->pending[(row_offset + j) * c->n_layer + layer];
            for (int k = 0; k < c->n_expert; ++k) {
                std::memcpy(p.logits + k, data + j * t->nb[1] + k * t->nb[0], sizeof(float));
            }
            p.have_logits = true;
        }
    } else {
        if (t->type != GGML_TYPE_F32 || t->ne[0] != c->n_embd || t->nb[0] != sizeof(float)) {
            c->failed = true;
            c->err = "bad hidden tensor " + std::string(t->name);
            return false;
        }
        for (int64_t j = 0; j < nt; ++j) {
            pending_t & p = c->pending[(row_offset + j) * c->n_layer + layer];
            const uint8_t * row = data + j * t->nb[1];
            for (int k = 0; k < c->n_embd; ++k) {
                float v;
                std::memcpy(&v, row + k * t->nb[0], sizeof(float));
                p.hidden[k] = ggml_fp32_to_fp16(v);
            }
            p.have_hidden = true;
        }
    }
    return true;
}

static void write_header(FILE * f, int n_layer, int n_expert, int n_used, int n_embd) {
    char magic[8] = { 'M', 'O', 'E', 'T', 'R', '0', '1', '\0' };
    std::fwrite(magic, 1, 8, f);
    uint32_t v = TRACE_VERSION;
    uint32_t a = (uint32_t) n_layer, b = (uint32_t) n_expert, c = (uint32_t) n_used, d = (uint32_t) n_embd;
    uint32_t rb = 4400;
    std::fwrite(&v, 4, 1, f);
    std::fwrite(&a, 4, 1, f);
    std::fwrite(&b, 4, 1, f);
    std::fwrite(&c, 4, 1, f);
    std::fwrite(&d, 4, 1, f);
    std::fwrite(&rb, 4, 1, f);
}

static bool flush_pending(trace_ctx * c) {
    if (c->failed) return false;
    if (!c->capture) return true;
    if (c->out == nullptr) return true;
    for (uint32_t j = 0; j < c->expected_n; ++j) {
        for (int il = 0; il < c->n_layer; ++il) {
            pending_t & p = c->pending[j * c->n_layer + il];
            if (c->topk_only && !p.have_topk) continue; // last layer topk is cropped to the output token
            if (!p.have_topk || (!c->topk_only && (!p.have_logits || !p.have_hidden))) {
                c->failed = true;
                c->err = "incomplete record prompt=" + std::to_string(c->prompt_idx)
                       + " token=" + std::to_string(c->token_base + j)
                       + " layer=" + std::to_string(il);
                return false;
            }
            uint32_t prompt = c->prompt_idx;
            uint32_t token  = c->token_base + j;
            uint16_t layer  = (uint16_t) il;
            uint8_t  phase  = c->phase;
            uint8_t  pad    = 0;
            uint16_t nub    = (uint16_t) c->expected_n;
            uint16_t pad2   = 0;
            std::fwrite(&prompt, 4, 1, c->out);
            std::fwrite(&token,  4, 1, c->out);
            std::fwrite(&layer,  2, 1, c->out);
            std::fwrite(&phase,  1, 1, c->out);
            std::fwrite(&pad,    1, 1, c->out);
            std::fwrite(&nub,    2, 1, c->out);
            std::fwrite(&pad2,   2, 1, c->out);
            std::fwrite(p.topk,   4, c->n_used,   c->out);
            std::fwrite(p.logits, 4, c->n_expert, c->out);
            std::fwrite(p.hidden, 2, c->n_embd,   c->out);
            ++c->records;
        }
    }
    return true;
}

static void batch_set_tokens(llama_batch_ext * b, const llama_token * toks, int n, llama_pos pos0,
                             bool logits_last, bool all_outputs) {
    llama_batch_ext_clear(b);
    for (int i = 0; i < n; ++i) {
        const int32_t idx = llama_batch_ext_add_token(b, 0, toks[i]);
        llama_pos pos = pos0 + i;
        llama_batch_ext_set_pos(b, idx, &pos);
        if (all_outputs || (logits_last && i == n - 1)) {
            llama_batch_ext_set_output_logits(b, idx, true);
        }
    }
}

static bool run_bench(trace_ctx * c, llama_batch_ext * batch, const llama_vocab * vocab,
                      const prompt_t & p, int max_prompt_tokens, int n_predict,
                      double & tps, int & n_gen, double & secs) {
    int n_prompt = -llama_tokenize(vocab, p.text.c_str(), p.text.size(), nullptr, 0, true, true);
    if (n_prompt <= 0) return false;
    std::vector<llama_token> toks((size_t) n_prompt);
    if (llama_tokenize(vocab, p.text.c_str(), p.text.size(), toks.data(), toks.size(), true, true) < 0) return false;
    const int n_original = n_prompt;
    if (n_prompt > max_prompt_tokens) n_prompt = max_prompt_tokens;
    toks.resize((size_t) n_prompt);

    llama_memory_clear(llama_get_memory(c->ctx), true);
    c->token_base = 0;
    c->expected_n = (uint32_t) n_prompt;
    c->phase = 0;
    if (c->capture) c->pending.assign((size_t) n_prompt * c->n_layer, pending_t{});
    batch_set_tokens(batch, toks.data(), n_prompt, 0, true, false);
    if (llama_process(c->ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) return false;
    if (c->capture && !flush_pending(c)) return false;

    int n_past = n_prompt;
    n_gen = 0;
    const int64_t t0 = ggml_time_us();
    for (int g = 0; g < n_predict; ++g) {
        const float * logits = llama_get_logits_ith(c->ctx, -1);
        if (!logits) return false;
        int best = 0;
        for (int i = 1; i < c->n_vocab; ++i) if (logits[i] > logits[best]) best = i;
        const llama_token next = (llama_token) best;
        if (llama_vocab_is_eog(vocab, next)) break;
        c->token_base = (uint32_t) n_past;
        c->expected_n = 1;
        c->phase = 1;
        if (c->capture) c->pending.assign((size_t) c->n_layer, pending_t{});
        batch_set_tokens(batch, &next, 1, n_past, true, false);
        if (llama_process(c->ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) return false;
        if (c->capture && !flush_pending(c)) return false;
        ++n_past;
        ++n_gen;
    }
    const int64_t t1 = ggml_time_us();
    secs = (t1 - t0) / 1e6;
    tps = n_gen / secs;
    std::printf("PROMPT %u split=%s id=%s tokens=%d (from %d) generated=%d time=%.3f s\n",
                c->prompt_idx, p.split.c_str(), p.id.c_str(), n_prompt, n_original,
                n_gen, (t1 - t0) / 1e6);
    std::fflush(stdout);
    return true;
}

static bool dump_final(trace_ctx * c) {
    if (!c->final_out) return true;
    const float * logits = llama_get_logits_ith(c->ctx, -1);
    if (!logits) { c->failed = true; c->err = "no final logits"; return false; }
    std::fwrite(logits, sizeof(float), (size_t) c->n_vocab, c->final_out);
    return true;
}

static bool run_prompt(trace_ctx * c, llama_batch_ext * batch, const llama_vocab * vocab,
                       const prompt_t & p, int max_prompt_tokens, int n_predict, bool verbose) {
    int n_prompt = -llama_tokenize(vocab, p.text.c_str(), p.text.size(), nullptr, 0, true, true);
    if (n_prompt <= 0) { c->failed = true; c->err = "tokenize failed"; return false; }
    std::vector<llama_token> toks((size_t) n_prompt);
    if (llama_tokenize(vocab, p.text.c_str(), p.text.size(), toks.data(), toks.size(), true, true) < 0) {
        c->failed = true; c->err = "tokenize failed"; return false;
    }
    const int n_original = n_prompt;
    if (n_prompt > max_prompt_tokens) n_prompt = max_prompt_tokens;
    toks.resize((size_t) n_prompt);

    llama_memory_clear(llama_get_memory(c->ctx), true);

    const int64_t t0 = ggml_time_us();

    c->token_base = 0;
    c->expected_n = (uint32_t) n_prompt;
    c->phase = 0;
    c->pending.assign((size_t) n_prompt * c->n_layer, pending_t{});
    batch_set_tokens(batch, toks.data(), n_prompt, 0, true, c->all_outputs);
    if (llama_process(c->ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
        c->failed = true; c->err = "prefill failed"; return false;
    }
    if (!flush_pending(c)) return false;
    if (!dump_final(c)) return false;

    int n_past = n_prompt;
    int n_gen = 0;
    llama_token next = LLAMA_TOKEN_NULL;
    std::vector<llama_token> gen_ids;
    for (int g = 0; g < n_predict; ++g) {
        const float * logits = llama_get_logits_ith(c->ctx, -1);
        if (!logits) { c->failed = true; c->err = "no logits"; return false; }
        int best = 0;
        for (int i = 1; i < c->n_vocab; ++i) if (logits[i] > logits[best]) best = i;
        next = (llama_token) best;
        if (llama_vocab_is_eog(vocab, next)) break;
        gen_ids.push_back(next);

        c->token_base = (uint32_t) n_past;
        c->expected_n = 1;
        c->phase = 1;
        c->pending.assign((size_t) c->n_layer, pending_t{});
        batch_set_tokens(batch, &next, 1, n_past, true, c->all_outputs);
        if (llama_process(c->ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
            c->failed = true; c->err = "decode failed"; return false;
        }
        if (!flush_pending(c)) return false;
        if (!dump_final(c)) return false;
        ++n_past;
        ++n_gen;
    }

    const int64_t t1 = ggml_time_us();
    if (c->print_text) {
        std::printf("TEXT id=%s tokens=", p.id.c_str());
        for (llama_token t : gen_ids) std::printf("%d,", (int) t);
        std::printf(" bytes=\"");
        for (llama_token t : gen_ids) {
            char buf[256];
            int32_t n = llama_token_to_piece(vocab, t, buf, (int32_t) sizeof(buf), 0, false);
            if (n < 0) {
                std::vector<char> big((size_t) -n);
                n = llama_token_to_piece(vocab, t, big.data(), (int32_t) big.size(), 0, false);
                if (n > 0) std::fwrite(big.data(), 1, (size_t) n, stdout);
            } else if (n > 0) {
                std::fwrite(buf, 1, (size_t) n, stdout);
            }
        }
        std::printf("\"\n");
        std::fflush(stdout);
    }
    if (verbose) {
        std::printf("PROMPT %u split=%s id=%s tokens=%d (from %d) generated=%d time=%.3f s\n",
                    c->prompt_idx, p.split.c_str(), p.id.c_str(), n_prompt, n_original,
                    n_gen, (t1 - t0) / 1e6);
        std::fflush(stdout);
    }
    return true;
}

struct args_t {
    std::string model;
    std::string prompts;
    std::string out;
    std::string mode = "trace";
    std::string hook = "on";
    std::string experts = "off";
    std::string repack = "on";
    std::string index_out;
    std::string residency_out;
    std::string trace_out;
    bool trace_topk_only = false;
    bool print_text = false;
    std::string split_mode = "layer";
    std::string override_tensor;
    bool check_lora = false;
    int n_gpu_layers = 0;
    bool use_mlock = false;
    int runs = 3;
    int threads = 4;
    int max_prompt_tokens = 96;
    int n_predict = 16;
    int n_ctx = 256;
    int limit = 0;
    int bank_slots = 0;
    bool any_dims = false;
};

static bool parse_args(int argc, char ** argv, args_t & a) {
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto need = [&](const char * what) -> const char * {
            if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", what); std::exit(2); }
            return argv[++i];
        };
        if      (k == "--model")   a.model = need("--model");
        else if (k == "--prompts") a.prompts = need("--prompts");
        else if (k == "--out")     a.out = need("--out");
        else if (k == "--mode")    a.mode = need("--mode");
        else if (k == "--hook")    a.hook = need("--hook");
        else if (k == "--moe-experts-ondisk") a.experts = need("--moe-experts-ondisk");
        else if (k == "--repack")             a.repack = need("--repack");
        else if (k == "--moe-bank-slots")     a.bank_slots = std::atoi(need("--moe-bank-slots"));
        else if (k == "--dump-expert-index")  a.index_out = need("--dump-expert-index");
        else if (k == "--residency")          a.residency_out = need("--residency");
        else if (k == "--trace-out")          a.trace_out = need("--trace-out");
        else if (k == "--trace-topk-only")    a.trace_topk_only = true;
        else if (k == "--print-text")         a.print_text = true;
        else if (k == "--n-gpu-layers")       a.n_gpu_layers = std::atoi(need("--n-gpu-layers"));
        else if (k == "--split-mode")         a.split_mode = need("--split-mode");
        else if (k == "--override-tensor")    a.override_tensor = need("--override-tensor");
        else if (k == "--check-lora")         a.check_lora = true;
        else if (k == "--mlock")              a.use_mlock = std::string(need("--mlock")) == "on";
        else if (k == "--runs")    a.runs = std::atoi(need("--runs"));
        else if (k == "--threads") a.threads = std::atoi(need("--threads"));
        else if (k == "--max-prompt-tokens") a.max_prompt_tokens = std::atoi(need("--max-prompt-tokens"));
        else if (k == "--n-predict") a.n_predict = std::atoi(need("--n-predict"));
        else if (k == "--n-ctx") a.n_ctx = std::atoi(need("--n-ctx"));
        else if (k == "--limit") a.limit = std::atoi(need("--limit"));
        else if (k == "--any-dims") a.any_dims = true;
        else { std::fprintf(stderr, "unknown arg %s\n", k.c_str()); return false; }
    }
    if (a.model.empty()) { std::fprintf(stderr, "--model required\n"); return false; }
    if (a.experts != "on" && a.experts != "off") {
        std::fprintf(stderr, "--moe-experts-ondisk must be on or off\n"); return false;
    }
    if (a.repack != "on" && a.repack != "off") {
        std::fprintf(stderr, "--repack must be on or off\n"); return false;
    }
    if (a.mode == "residency" && a.residency_out.empty()) {
        std::fprintf(stderr, "--residency required for mode residency\n"); return false;
    }
    if (a.split_mode != "layer" && a.split_mode != "tensor") {
        std::fprintf(stderr, "--split-mode must be layer or tensor\n"); return false;
    }
    if (a.mode != "dump-nodes" && a.mode != "export-router" && a.mode != "bench" &&
        a.mode != "index" && a.mode != "residency" && a.out.empty()) {
        std::fprintf(stderr, "--out required\n"); return false;
    }
    if ((a.mode == "trace" || a.mode == "logits" || a.mode == "bench") && a.prompts.empty()) {
        std::fprintf(stderr, "--prompts required\n"); return false;
    }
    return true;
}

static bool read_meta_int(const llama_model * model, const char * key, int & out) {
    char buf[64] = {0};
    if (llama_model_meta_val_str(model, key, buf, sizeof(buf)) < 0) return false;
    char * end = nullptr;
    errno = 0;
    const long v = std::strtol(buf, &end, 10);
    if (errno != 0 || end == buf) return false;
    out = (int) v;
    return true;
}

static bool read_hparams(const llama_model * model, int & n_layer, int & n_expert,
                         int & n_used, int & n_embd) {
    char arch[64] = {0};
    if (llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch)) < 0) return false;
    n_layer = (int) llama_model_n_layer(model);
    n_embd  = (int) llama_model_n_embd(model);
    char key[128];
    std::snprintf(key, sizeof(key), "%s.expert_count", arch);
    if (!read_meta_int(model, key, n_expert)) return false;
    std::snprintf(key, sizeof(key), "%s.expert_used_count", arch);
    if (!read_meta_int(model, key, n_used)) return false;
    return true;
}

static bool export_router(const args_t & a) {
    gguf_init_params gp;
    gp.no_alloc = true;
    gp.ctx = nullptr;
    gguf_context * gf = gguf_init_from_file(a.model.c_str(), gp);
    if (!gf) { std::fprintf(stderr, "gguf_init_from_file failed\n"); return false; }

    auto get_u32 = [&](const char * key, uint32_t & v) -> bool {
        const int64_t id = gguf_find_key(gf, key);
        if (id < 0 || gguf_get_kv_type(gf, id) != GGUF_TYPE_UINT32) return false;
        v = gguf_get_val_u32(gf, id);
        return true;
    };
    uint32_t n_layer = 0, n_expert = 0, n_embd = 0;
    if (!get_u32("olmoe.block_count", n_layer) ||
        !get_u32("olmoe.expert_count", n_expert) ||
        !get_u32("olmoe.embedding_length", n_embd)) {
        std::fprintf(stderr, "missing olmoe hparams in GGUF\n");
        gguf_free(gf);
        return false;
    }

    FILE * src = std::fopen(a.model.c_str(), "rb");
    if (!src) { gguf_free(gf); return false; }
    const std::string wr_path = a.out + ".router.bin";
    const std::string wn_path = a.out + ".norm.bin";
    const std::string tx_path = a.out + ".router.txt";
    FILE * wr = std::fopen(wr_path.c_str(), "wb");
    FILE * wn = std::fopen(wn_path.c_str(), "wb");
    FILE * tx = std::fopen(tx_path.c_str(), "w");
    if (!wr || !wn || !tx) {
        std::fprintf(stderr, "cannot open router outputs\n");
        if (wr) std::fclose(wr);
        if (wn) std::fclose(wn);
        if (tx) std::fclose(tx);
        std::fclose(src);
        gguf_free(gf);
        return false;
    }

    const uint64_t data_off = gguf_get_data_offset(gf);
    std::vector<uint8_t> buf;
    bool ok = true;
    for (uint32_t il = 0; il < n_layer && ok; ++il) {
        char name[128];
        auto copy = [&](const char * suffix, FILE * dst, uint32_t ne0, uint32_t ne1) -> bool {
            std::snprintf(name, sizeof(name), "blk.%u.%s", il, suffix);
            const int64_t id = gguf_find_tensor(gf, name);
            if (id < 0) { std::fprintf(stderr, "missing tensor %s\n", name); return false; }
            if (gguf_get_tensor_type(gf, id) != GGML_TYPE_F32) {
                std::fprintf(stderr, "tensor %s is not f32\n", name);
                return false;
            }
            const int64_t * ne = gguf_get_tensor_ne(gf, id);
            if (ne[0] != (int64_t) ne0 || ne[1] != (int64_t) ne1) {
                std::fprintf(stderr, "tensor %s dims (%lld,%lld) != (%u,%u)\n", name,
                             (long long) ne[0], (long long) ne[1], ne0, ne1);
                return false;
            }
            const size_t nbytes = (size_t) ne0 * ne1 * sizeof(float);
            buf.resize(nbytes);
            const uint64_t off = data_off + gguf_get_tensor_offset(gf, id);
            if (::fseeko(src, (off_t) off, SEEK_SET) != 0) return false;
            if (std::fread(buf.data(), 1, nbytes, src) != nbytes) return false;
            return std::fwrite(buf.data(), 1, nbytes, dst) == nbytes;
        };
        ok = copy("ffn_gate_inp.weight", wr, n_embd, n_expert) &&
             copy("ffn_norm.weight",     wn, n_embd, 1);
    }

    std::fprintf(tx, "n_layer %u\nn_expert %u\nn_embd %u\n", n_layer, n_expert, n_embd);
    std::fprintf(tx, "router_f32_row_major [n_expert][n_embd] per layer, concatenated\n");
    std::fprintf(tx, "norm_f32 [n_embd] per layer, concatenated\n");
    std::fclose(wr);
    std::fclose(wn);
    std::fclose(tx);
    std::fclose(src);
    gguf_free(gf);
    return ok;
}

static bool dump_expert_index(const llama_model * model, const std::string & path) {
    const uint32_t n = llama_model_moe_expert_count(model);
    const uint16_t n_shard = llama_model_moe_expert_shard_count(model);

    FILE * f = std::fopen(path.c_str(), "wb");
    if (!f) {
        std::fprintf(stderr, "cannot write %s: %s\n", path.c_str(), std::strerror(errno));
        return false;
    }

    std::fprintf(f, "# shards %u entries %u\n", n_shard, n);
    for (uint16_t s = 0; s < n_shard; ++s) {
        std::fprintf(f, "SHARD %u %s\n", s, llama_model_moe_expert_shard(model, s));
    }
    for (uint32_t i = 0; i < n; ++i) {
        llama_moe_expert_entry e;
        if (!llama_model_moe_expert_get(model, i, &e)) {
            std::fclose(f);
            return false;
        }
        std::fprintf(f, "ENTRY %d %d %d %u %llu %u\n", e.layer, e.kind, e.expert, (unsigned) e.shard,
                     (unsigned long long) e.offs, (unsigned) e.nbytes);
    }
    std::fclose(f);
    return true;
}

// counts resident pages of the expert ranges with mincore; the mapping alone does not fault them in
static bool residency_report(const llama_model * model, const std::string & path) {
    const uint32_t n = llama_model_moe_expert_count(model);
    const uint16_t n_shard = llama_model_moe_expert_shard_count(model);

    FILE * f = std::fopen(path.c_str(), "wb");
    if (!f) {
        std::fprintf(stderr, "cannot write %s: %s\n", path.c_str(), std::strerror(errno));
        return false;
    }

    std::fprintf(f, "# shards %u entries %u page=%ld\n", n_shard, n, sysconf(_SC_PAGESIZE));

#if defined(__linux__)
    const long page = sysconf(_SC_PAGESIZE);
    std::map<uint16_t, std::pair<const char *, size_t>> maps;
    for (uint16_t s = 0; s < n_shard; ++s) {
        const char * p = llama_model_moe_expert_shard(model, s);
        const int fd = p ? open(p, O_RDONLY) : -1;
        if (fd < 0) {
            std::fprintf(f, "SHARD %u open failed\n", s);
            continue;
        }
        struct stat st;
        if (fstat(fd, &st) != 0) { close(fd); continue; }
        void * addr = mmap(nullptr, (size_t) st.st_size, PROT_READ, MAP_SHARED, fd, 0);
        close(fd);
        if (addr == MAP_FAILED) {
            std::fprintf(f, "SHARD %u mmap failed\n", s);
            continue;
        }
        maps[s] = std::make_pair((const char *) addr, (size_t) st.st_size);
    }

    uint64_t bytes_by_kind[4] = {0, 0, 0, 0};
    uint64_t res_by_kind[4]   = {0, 0, 0, 0};
    uint64_t pages_by_kind[4] = {0, 0, 0, 0};
    uint64_t rpages_by_kind[4] = {0, 0, 0, 0};
    uint64_t interior_pages_by_kind[4] = {0, 0, 0, 0};
    uint64_t interior_rpages_by_kind[4] = {0, 0, 0, 0};

    for (uint32_t i = 0; i < n; ++i) {
        llama_moe_expert_entry e;
        if (!llama_model_moe_expert_get(model, i, &e)) {
            std::fclose(f);
            return false;
        }
        const int kind = (e.kind >= 0 && e.kind < 4) ? e.kind : 0;
        bytes_by_kind[kind] += e.nbytes;

        auto it = maps.find(e.shard);
        if (it == maps.end()) {
            continue;
        }
        size_t first = ((size_t) e.offs) & ~((size_t) page - 1);
        size_t last  = (((size_t) e.offs + e.nbytes) + page - 1) & ~((size_t) page - 1);
        last = std::min(last, (size_t) it->second.second);
        if (last <= first) {
            continue;
        }
        const size_t npages = (last - first) / page;
        std::vector<unsigned char> vec(npages);
        if (mincore((void *) (it->second.first + first), last - first, vec.data()) != 0) {
            std::fprintf(f, "ENTRY %d %d %d mincore failed: %s\n", e.layer, e.kind, e.expert, std::strerror(errno));
            continue;
        }
        size_t rpages = 0;
        for (size_t k = 0; k < npages; ++k) {
            if (vec[k] & 1) {
                rpages++;
            }
        }
        pages_by_kind[kind] += npages;
        rpages_by_kind[kind] += rpages;
        res_by_kind[kind] += (uint64_t) rpages * page;

        // pages fully inside the entry: no resident tensor shares them
        const size_t in_first = (((size_t) e.offs + page - 1) / page) * page;
        const size_t in_last  = (((size_t) e.offs + e.nbytes) / page) * page;
        if (in_last > in_first) {
            const size_t in_npages = (in_last - in_first) / page;
            std::vector<unsigned char> ivec(in_npages);
            if (mincore((void *) (it->second.first + in_first), in_last - in_first, ivec.data()) != 0) {
                std::fprintf(f, "ENTRY %d %d %d interior mincore failed: %s\n", e.layer, e.kind, e.expert, std::strerror(errno));
                continue;
            }
            size_t r = 0;
            for (size_t k = 0; k < in_npages; ++k) {
                if (ivec[k] & 1) {
                    r++;
                }
            }
            interior_pages_by_kind[kind] += in_npages;
            interior_rpages_by_kind[kind] += r;
            if (r > 0) {
                std::fprintf(f, "RESIDENT_ENTRY layer=%d kind=%d expert=%d interior_pages=%llu resident_pages=%llu offs=%llu nbytes=%u\n",
                        e.layer, e.kind, e.expert, (unsigned long long) in_npages,
                        (unsigned long long) r, (unsigned long long) e.offs, e.nbytes);
            }
        }
    }

    for (auto & m : maps) {
        munmap((void *) m.second.first, m.second.second);
    }

    static const char * names[4] = {"gate", "up", "down", "gate_up"};
    for (int k = 0; k < 4; ++k) {
        std::fprintf(f, "RESIDENT kind=%s bytes=%llu resident_bytes=%llu pages=%llu resident_pages=%llu\n",
                     names[k], (unsigned long long) bytes_by_kind[k], (unsigned long long) res_by_kind[k],
                     (unsigned long long) pages_by_kind[k], (unsigned long long) rpages_by_kind[k]);
        std::fprintf(f, "INTERIOR kind=%s pages=%llu resident_pages=%llu\n",
                     names[k], (unsigned long long) interior_pages_by_kind[k],
                     (unsigned long long) interior_rpages_by_kind[k]);
    }
#else
    std::fprintf(f, "RESIDENT unsupported\n");
#endif

    std::fclose(f);
    return true;
}

static void drop_file_cache(const std::string & path) {
#if defined(__linux__)
    const int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        return;
    }
    if (posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED) != 0) {
        std::fprintf(stderr, "warning: posix_fadvise(DONTNEED) failed for %s: %s\n",
                path.c_str(), std::strerror(errno));
    }
    close(fd);
#else
    (void) path;
#endif
}

int main(int argc, char ** argv) {
    args_t a;
    if (!parse_args(argc, argv, a)) return 2;

    if (a.mode == "export-router") {
        const bool ok = export_router(a);
        std::printf("export-router %s\n", ok ? "OK" : "FAIL");
        return ok ? 0 : 1;
    }

    std::vector<prompt_t> prompts;
    std::string err;
    if (a.mode == "trace" || a.mode == "logits" || a.mode == "bench") {
        if (!load_manifest(a.prompts, prompts, err)) {
            std::fprintf(stderr, "%s\n", err.c_str());
            return 1;
        }
        if (a.limit > 0 && (int) prompts.size() > a.limit) prompts.resize((size_t) a.limit);
    } else {
        prompt_t p;
        p.split = "train";
        p.id = "dump";
        p.text = "The quick brown fox jumps over the lazy dog.";
        prompts.push_back(p);
    }

    if (a.mode == "residency") {
        // cold-cache run: do not inherit pages from an earlier run
        drop_file_cache(a.model);
    }

    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = a.n_gpu_layers;
    mp.split_mode = a.split_mode == "tensor" ? LLAMA_SPLIT_MODE_TENSOR : LLAMA_SPLIT_MODE_LAYER;
    mp.load_mode = a.use_mlock ? LLAMA_LOAD_MODE_MMAP_MLOCK : LLAMA_LOAD_MODE_MMAP;
    mp.moe_experts_ondisk = (a.experts == "on");
    mp.use_extra_bufts = (a.repack == "on");
    std::vector<llama_model_tensor_buft_override> overrides;
    if (!a.override_tensor.empty()) {
        ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        overrides.push_back({ a.override_tensor.c_str(), dev ? ggml_backend_dev_buffer_type(dev) : nullptr });
        overrides.push_back({ nullptr, nullptr });
        mp.tensor_buft_overrides = overrides.data();
    }
    mp.progress_callback = progress_cb;
    mp.progress_callback_user_data = nullptr;
    llama_model * model = llama_model_load_from_file(a.model.c_str(), mp);
    if (!model) { std::fprintf(stderr, "model load failed\n"); return 1; }
    {
        struct rusage ru;
        getrusage(RUSAGE_SELF, &ru);
        std::printf("LOAD maxrss_kib=%ld progress_max=%.6f progress_full=%d\n",
                    (long) ru.ru_maxrss, g_progress_max, g_progress_max >= 0.9999f ? 1 : 0);
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    const int n_layer = (int) llama_model_n_layer(model);
    const int n_embd = (int) llama_model_n_embd(model);
    int n_expert = 0, n_used = 0;
    {
        int gl = n_layer, ge = 0, gu = 0, gd = n_embd;
        if (!read_hparams(model, gl, ge, gu, gd)) {
            std::fprintf(stderr, "cannot read MoE hparams from the model\n");
            llama_model_free(model);
            llama_backend_free();
            return 1;
        }
        if (gl != n_layer || gd != n_embd) {
            std::fprintf(stderr, "model API and metadata disagree: layers %d/%d embd %d/%d\n",
                         gl, n_layer, gd, n_embd);
            llama_model_free(model);
            llama_backend_free();
            return 1;
        }
        n_expert = ge;
        n_used = gu;
        std::printf("DIMS n_layer=%d n_expert=%d n_expert_used=%d n_embd=%d\n",
                    n_layer, n_expert, n_used, n_embd);
    }

    if (!a.index_out.empty()) {
        if (!dump_expert_index(model, a.index_out)) {
            llama_model_free(model);
            llama_backend_free();
            return 1;
        }
        std::printf("INDEX entries=%u shards=%u file=%s\n",
                    llama_model_moe_expert_count(model),
                    (unsigned) llama_model_moe_expert_shard_count(model), a.index_out.c_str());
    }

    if (a.mode == "index" || a.mode == "residency") {
        if (a.mode == "residency") {
            if (a.residency_out.empty()) {
                std::fprintf(stderr, "--residency required for mode residency\n");
                llama_model_free(model);
                llama_backend_free();
                return 2;
            }
            if (!residency_report(model, a.residency_out)) {
                llama_model_free(model);
                llama_backend_free();
                return 1;
            }
            std::printf("RESIDENCY file=%s\n", a.residency_out.c_str());
        }
        llama_model_free(model);
        llama_backend_free();
        return 0;
    }

    if (a.mode == "dump-nodes") {
        trace_ctx c;
        c.dump_nodes = true;
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = 32;
        cp.n_batch = 16;
        cp.n_ubatch = 16;
        cp.n_threads = a.threads;
        cp.n_threads_batch = a.threads;
        cp.moe_bank_slots = a.bank_slots;
        cp.no_perf = false;
        cp.cb_eval = trace_cb;
        cp.cb_eval_user_data = &c;
        llama_context * ctx = llama_init_from_model(model, cp);
        if (!ctx) { std::fprintf(stderr, "ctx init failed\n"); return 1; }
        int n_prompt = -llama_tokenize(vocab, prompts[0].text.c_str(), prompts[0].text.size(), nullptr, 0, true, true);
        std::vector<llama_token> toks((size_t) n_prompt);
        llama_tokenize(vocab, prompts[0].text.c_str(), prompts[0].text.size(), toks.data(), toks.size(), true, true);
        llama_batch_ext * batch = llama_batch_ext_init(ctx);
        batch_set_tokens(batch, toks.data(), 1, 0, true, false);
        llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
        llama_batch_ext_free(batch);
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 0;
    }

    if (!a.any_dims && (n_expert != MAX_EXPERT || n_used != MAX_USED || n_embd != MAX_EMBD)) {
        std::fprintf(stderr, "unexpected model dims: n_expert=%d n_used=%d n_embd=%d\n",
                     n_expert, n_used, n_embd);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    if (a.mode == "bench") {
        trace_ctx c;
        c.hook_on = (a.hook == "on");
        c.capture = !a.trace_out.empty();
        c.topk_only = a.trace_topk_only;
        c.n_layer = n_layer;
        c.n_expert = n_expert;
        c.n_used = n_used;
        c.n_embd = n_embd;
        c.n_vocab = n_vocab;
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = (uint32_t) a.n_ctx;
        cp.n_batch = (uint32_t) std::min(a.n_ctx, 256);
        cp.n_ubatch = cp.n_batch;
        cp.n_threads = a.threads;
        cp.n_threads_batch = a.threads;
        cp.moe_bank_slots = a.bank_slots;
        cp.cb_eval = c.hook_on ? trace_cb : nullptr;
        cp.cb_eval_user_data = &c;
        c.ctx = llama_init_from_model(model, cp);
        if (!c.ctx) { std::fprintf(stderr, "ctx init failed\n"); return 1; }
        if (!a.trace_out.empty()) {
            c.out = std::fopen(a.trace_out.c_str(), "wb");
            if (!c.out) { std::fprintf(stderr, "cannot open %s\n", a.trace_out.c_str()); return 1; }
            write_header(c.out, n_layer, n_expert, n_used, n_embd);
        }
        llama_batch_ext * batch = llama_batch_ext_init(c.ctx);
        std::vector<double> run_tps;
        int total_tokens = 0;
        bool ok = true;
        for (int run = 0; run < a.runs && ok; ++run) {
            double sum_secs = 0.0;
            int sum_tok = 0;
            for (size_t i = 0; i < prompts.size() && ok; ++i) {
                double tps = 0.0, secs = 0.0;
                int ng = 0;
                try {
                    ok = run_bench(&c, batch, vocab, prompts[i], a.max_prompt_tokens, a.n_predict, tps, ng, secs);
                } catch (const std::exception & e) {
                    std::fprintf(stderr, "HARNESS ERROR: %s\n", e.what());
                    ok = false;
                }
                sum_secs += secs;
                sum_tok += ng;
            }
            const double tps = sum_tok / sum_secs;
            run_tps.push_back(tps);
            total_tokens += sum_tok;
            std::printf("BENCH hook=%s run=%d tokens=%d tps=%.3f\n",
                        a.hook.c_str(), run + 1, sum_tok, tps);
            std::fflush(stdout);
        }
        std::sort(run_tps.begin(), run_tps.end());
        if (!run_tps.empty()) {
            std::printf("BENCH SUMMARY hook=%s runs=%d tokens=%d tps_min=%.3f tps_median=%.3f tps_max=%.3f\n",
                        a.hook.c_str(), (int) run_tps.size(), total_tokens, run_tps.front(),
                        run_tps[run_tps.size() / 2], run_tps.back());
        }
        llama_batch_ext_free(batch);
        llama_free(c.ctx);
        if (c.out) { std::fclose(c.out); c.out = nullptr; }
        llama_model_free(model);
        llama_backend_free();
        return ok ? 0 : 1;
    }

    trace_ctx c;
    c.hook_on = (a.hook == "on");
    c.all_outputs = (a.mode == "trace");
    c.capture = true;
    c.n_layer = n_layer;
    c.n_expert = n_expert;
    c.n_used = n_used;
    c.n_embd = n_embd;
    c.n_vocab = n_vocab;

    if (a.mode == "trace") {
        c.out = std::fopen(a.out.c_str(), "wb");
        if (!c.out) { std::fprintf(stderr, "cannot open %s\n", a.out.c_str()); return 1; }
        write_header(c.out, n_layer, n_expert, n_used, n_embd);
    }
    if (a.mode == "logits") {
        const std::string fp = a.out + ".final.bin";
        c.final_out = std::fopen(fp.c_str(), "wb");
        if (!c.final_out) { std::fprintf(stderr, "cannot open %s\n", fp.c_str()); return 1; }
    }
    c.topk_only = a.trace_topk_only;
    c.print_text = a.print_text;
    if (!a.trace_out.empty()) {
        c.out = std::fopen(a.trace_out.c_str(), "wb");
        if (!c.out) { std::fprintf(stderr, "cannot open %s\n", a.trace_out.c_str()); return 1; }
        write_header(c.out, n_layer, n_expert, n_used, n_embd);
    }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) a.n_ctx;
    cp.n_batch = (uint32_t) std::min(a.n_ctx, 256);
    cp.n_ubatch = cp.n_batch;
    cp.n_threads = a.threads;
    cp.n_threads_batch = a.threads;
    cp.moe_bank_slots = a.bank_slots;
    cp.no_perf = false;
    cp.cb_eval = c.hook_on ? trace_cb : nullptr;
    cp.cb_eval_user_data = &c;
    c.ctx = llama_init_from_model(model, cp);
    if (!c.ctx) { std::fprintf(stderr, "ctx init failed\n"); return 1; }

    if (a.check_lora) {
        llama_adapter_lora * dummy = nullptr;
        llama_adapter_lora ** adapters = &dummy;
        float scale = 1.0f;
        const int32_t rc = llama_set_adapters_lora(c.ctx, adapters, 1, &scale);
        std::printf("LORA_REFUSAL rc=%d\n", (int) rc);
        std::fflush(stdout);
        if (c.final_out) { std::fclose(c.final_out); c.final_out = nullptr; }
        llama_free(c.ctx);
        llama_model_free(model);
        llama_backend_free();
        return 0;
    }

    llama_batch_ext * batch = llama_batch_ext_init(c.ctx);

    bool ok = true;
    for (size_t i = 0; i < prompts.size() && ok; ++i) {
        c.prompt_idx = (uint32_t) i;
        try {
            ok = run_prompt(&c, batch, vocab, prompts[i], a.max_prompt_tokens, a.n_predict, true) && !c.failed;
        } catch (const std::exception & e) {
            std::fprintf(stderr, "HARNESS ERROR: %s\n", e.what());
            ok = false;
        }
        if (!ok) std::fprintf(stderr, "FAIL: %s\n", c.err.c_str());
    }

    llama_batch_ext_free(batch);
    llama_free(c.ctx);
    llama_model_free(model);
    llama_backend_free();

    if (c.out) {
        std::fclose(c.out);
        if (ok) {
            std::printf("TRACE OK prompts=%zu records=%llu path=%s\n", prompts.size(),
                        (unsigned long long) c.records, a.out.c_str());
        } else {
            std::printf("TRACE FAIL path=%s\n", a.out.c_str());
        }
    }
    if (c.final_out) std::fclose(c.final_out);
    return ok ? 0 : 1;
}
