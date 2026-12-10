// test-moe-ssd-sync.cpp
//
// Prototype test: can an eval-callback keep a small "bank" of expert weights
// in sync with the router's top-k output on a CPU-only ggml graph?
//
// Graph per ubatch (CPU only, one scheduler split):
//   logits = gate * x ; probs = softmax ; topk = argsort_desc(probs)[:K]   <- node "selected_experts"
//   slots  = get_rows(slot_map, topk)                                       <- node "slots"
//   out    = mul_mat_id(bank, x, slots)
//
// The eval callback asks for a sync after "selected_experts" and after "slots".
//   post(selected_experts): read router ids, update the LRU cache, copy missing experts into the bank.
//   post(slots):            check slots + bank bytes against an independent oracle.
// The bank holds NS < NE experts, so the weights MUST come from the cache.
//
// Usage: test-moe-ssd-sync [--case=batch|seq|over|all] [--mutate=MODE]
//   MODE: skip | late | skip-bank-fill | perturb | no-invalidate | ref
// Exit: 0 all checks passed, 1 a check failed, 3 mutation not detected, 4 no checks ran.
//
// Rules for this file: no threads, no exit() in callbacks, nothing leaks (run under ASan).

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

static constexpr int D  = 64;  // n_in
static constexpr int F  = 64;  // n_out
static constexpr int NE = 16;  // experts
static constexpr int K  = 4;   // experts used per token
static constexpr int NS = 8;   // bank slots (NS < NE)

// Planned routing, in rank order (rank 0 gets the highest router logit).
static const int ROUTING[4][K] = {
    { 1,  0, 14,  8},
    { 5,  4,  6, 12},
    { 9,  8,  4, 11},
    {13, 12,  9, 15},
};

enum Mode { M_NONE, M_SKIP, M_LATE, M_SKIP_BANK_FILL, M_PERTURB, M_NO_INVALIDATE, M_REF };
static const char * MODE_NAMES[] = {"none", "skip", "late", "skip-bank-fill", "perturb", "no-invalidate", "ref"};

// ---------------------------------------------------------------- helpers

struct Lcg {
    uint64_t s;
    explicit Lcg(uint64_t seed) : s(seed) {}
    float next() { // (-1, 1), never exactly 0
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        float v = (float)((s >> 40) & 0xFFFFFF) / (float)0x1000000 * 2.0f - 1.0f;
        return v == 0.0f ? 1e-3f : v;
    }
};

static std::vector<std::vector<float>> make_store() { // store[e][o*D + i]
    Lcg r(12345);
    std::vector<std::vector<float>> st(NE, std::vector<float>(F * D));
    for (auto & e : st) for (auto & v : e) v = r.next();
    return st;
}

// ---------------------------------------------------------------- independent LRU oracle
// Deliberately a different data structure from Cache (MRU list vs. timestamps).

struct Oracle {
    std::vector<int> mru;               // least recent first
    std::map<int, int> slot_of;
    std::vector<int> slot_ex = std::vector<int>(NS, -1);
    int hits = 0, misses = 0, evictions = 0, n_unique = 0;
    bool over = false;

    static bool has(const std::vector<int> & v, int x) { return std::find(v.begin(), v.end(), x) != v.end(); }

    void process(const std::vector<int> & accesses) {
        std::vector<int> uniq;
        for (int e : accesses) if (!has(uniq, e)) uniq.push_back(e);
        n_unique = (int) uniq.size();
        over = n_unique > NS;
        if (over) return;
        for (int e : uniq) {
            if (slot_of.count(e)) {
                hits++;
            } else {
                misses++;
                int s = -1;
                for (int i = 0; i < NS; i++) if (slot_ex[i] < 0) { s = i; break; }
                if (s < 0) {
                    for (size_t j = 0; j < mru.size(); j++) {
                        if (!has(uniq, mru[j])) {
                            int victim = mru[j];
                            s = slot_of[victim];
                            slot_of.erase(victim);
                            mru.erase(mru.begin() + j);
                            evictions++;
                            break;
                        }
                    }
                }
                slot_ex[s] = e;
                slot_of[e] = s;
                mru.push_back(e);
                continue;
            }
            mru.erase(std::find(mru.begin(), mru.end(), e));
            mru.push_back(e);
        }
    }
};

// ---------------------------------------------------------------- cache under test

struct Cache {
    int  host[NE];          // expert -> slot, -1 if not resident
    int  slot_expert[NS];   // slot -> expert, -1 if free
    long stamp[NS];
    long clock = 0;
    int  hits = 0, misses = 0, evictions = 0;

    Cache() {
        for (int & h : host) h = -1;
        for (int & s : slot_expert) s = -1;
        for (long & s : stamp) s = 0;
    }
};

struct Ctx {
    Mode mode = M_NONE;
    const std::vector<std::vector<float>> * store = nullptr;
    ggml_tensor * bank = nullptr;
    ggml_tensor * smap = nullptr;

    Cache  cache;
    Oracle oracle;

    // current ubatch
    int nt = 0;
    int tok0 = 0;
    std::vector<int> planned;   // K*nt expert ids in access order
    std::vector<int> expected;  // expected slot for every access (from oracle)
    bool topk_done = false, slots_done = false;

    int  checks = 0;
    bool failed = false;
    bool overcap = false;
};

static bool fail(Ctx * c, const char * tag, const char * fmt, ...) {
    if (c->failed) return false;
    c->failed = true;
    char buf[512];
    va_list ap; va_start(ap, fmt); vsnprintf(buf, sizeof buf, fmt, ap); va_end(ap);
    printf("CHECK-%s FAILED (mode=%s): %s\n", tag, MODE_NAMES[c->mode], buf);
    fflush(stdout);
    return false;
}

static bool check(Ctx * c, bool ok, const char * tag, const char * fmt, ...) {
    c->checks++;
    if (ok) return true;
    char buf[512];
    va_list ap; va_start(ap, fmt); vsnprintf(buf, sizeof buf, fmt, ap); va_end(ap);
    return fail(c, tag, "%s", buf);
}

// Returns false if the ubatch needs more distinct experts than there are slots.
static bool cache_update(Ctx * c, const std::vector<int> & ids) {
    Cache & ca = c->cache;
    std::vector<int> uniq;
    for (int e : ids) if (!Oracle::has(uniq, e)) uniq.push_back(e);
    if ((int) uniq.size() > NS) {
        printf("OVER-CAPACITY: %d unique experts > %d slots\n", (int) uniq.size(), NS);
        fflush(stdout);
        return false;
    }
    for (int e : uniq) {
        int s = ca.host[e];
        if (s >= 0) {
            ca.hits++;
            ca.stamp[s] = ++ca.clock;
            printf("TRACE tok=%d expert=%2d HIT  slot=%d\n", c->tok0, e, s);
            continue;
        }
        ca.misses++;
        for (int i = 0; i < NS; i++) if (ca.slot_expert[i] < 0) { s = i; break; }
        if (s < 0) {
            long best = -1;
            for (int i = 0; i < NS; i++) {
                if (Oracle::has(uniq, ca.slot_expert[i])) continue;  // pinned: used by this ubatch
                if (best < 0 || ca.stamp[i] < best) { best = ca.stamp[i]; s = i; }
            }
            ca.evictions++;
            if (c->mode != M_NO_INVALIDATE) ca.host[ca.slot_expert[s]] = -1;
        }
        ca.slot_expert[s] = e;
        ca.host[e] = s;
        ca.stamp[s] = ++ca.clock;
        printf("TRACE tok=%d expert=%2d MISS slot=%d\n", c->tok0, e, s);
        if (c->mode != M_SKIP_BANK_FILL) {
            const std::vector<float> & w = (*c->store)[e];
            ggml_backend_tensor_set(c->bank, w.data(), (size_t) s * c->bank->nb[2], w.size() * sizeof(float));
        }
    }
    int32_t sm[NE];
    for (int e = 0; e < NE; e++) sm[e] = std::max(ca.host[e], 0);  // never -1: get_rows must stay in range
    ggml_backend_tensor_set(c->smap, sm, 0, sizeof sm);
    fflush(stdout);
    return true;
}

static bool check_cache_state(Ctx * c) {
    const Cache & ca = c->cache;
    bool ok = true;
    for (int e = 0; e < NE && ok; e++)
        if (ca.host[e] >= 0 && ca.slot_expert[ca.host[e]] != e)
            ok = check(c, false, "INVARIANT", "expert %d maps to slot %d which holds expert %d", e, ca.host[e], ca.slot_expert[ca.host[e]]);
    for (int s = 0; s < NS && ok; s++)
        if (ca.slot_expert[s] >= 0 && ca.host[ca.slot_expert[s]] != s)
            ok = check(c, false, "INVARIANT", "slot %d holds expert %d but expert maps to slot %d", s, ca.slot_expert[s], ca.host[ca.slot_expert[s]]);
    if (!ok) return false;
    c->checks++;
    for (int s = 0; s < NS; s++)
        if (!check(c, ca.slot_expert[s] == c->oracle.slot_ex[s], "ORACLE", "slot %d: cache holds %d, oracle %d", s, ca.slot_expert[s], c->oracle.slot_ex[s]))
            return false;
    return true;
}

// ---------------------------------------------------------------- eval callback

static bool on_topk(Ctx * c, ggml_tensor * t) {
    std::vector<int32_t> ids(K * c->nt);
    ggml_backend_tensor_get(t, ids.data(), 0, ids.size() * sizeof(int32_t));
    for (size_t i = 0; i < ids.size(); i++)
        if (!check(c, ids[i] == c->planned[i], "TOPK", "access %zu: router gave %d, planned %d", i, ids[i], c->planned[i])) return false;
    c->topk_done = true;
    if (c->mode == M_SKIP || c->mode == M_LATE) return true;  // update deliberately not done here
    std::vector<int> v(ids.begin(), ids.end());
    if (!cache_update(c, v)) { c->overcap = true; return false; }
    return check_cache_state(c);
}

static bool on_slots(Ctx * c, ggml_tensor * t) {
    if (!check(c, c->topk_done, "ORDER", "slots node ran before selected_experts was handled")) return false;
    if (c->mode == M_LATE) {                       // update after GET_ROWS already ran
        std::vector<int> v(c->planned.begin(), c->planned.end());
        if (!cache_update(c, v)) { c->overcap = true; return false; }
    }
    std::vector<int32_t> slots(K * c->nt);
    ggml_backend_tensor_get(t, slots.data(), 0, slots.size() * sizeof(int32_t));
    for (size_t i = 0; i < slots.size(); i++)
        if (!check(c, slots[i] == c->expected[i], "SLOTS", "access %zu (expert %d): get_rows gave slot %d, expected %d",
                   i, c->planned[i], slots[i], c->expected[i])) return false;

    // bank bytes: every resident slot must equal the store, full slot
    for (int s = 0; s < NS; s++) {
        int e = c->oracle.slot_ex[s];
        if (e < 0) continue;
        std::vector<float> got(F * D);
        ggml_backend_tensor_get(c->bank, got.data(), (size_t) s * c->bank->nb[2], got.size() * sizeof(float));
        const std::vector<float> & want = (*c->store)[e];
        if (!check(c, memcmp(got.data(), want.data(), got.size() * sizeof(float)) == 0, "BANKBYTES",
                   "slot %d should hold expert %d but bytes differ (first got %.4f want %.4f)", s, e, got[0], want[0])) return false;
    }
    if (c->mode == M_PERTURB) {                    // corrupt after the byte check; only the output check can see it
        int s = c->expected[0];
        float v;
        size_t off = (size_t) s * c->bank->nb[2];
        ggml_backend_tensor_get(c->bank, &v, off, sizeof v);
        v += 100.0f;
        ggml_backend_tensor_set(c->bank, &v, off, sizeof v);
    }
    c->slots_done = true;
    return true;
}

static bool eval_cb(ggml_tensor * t, bool ask, void * ud) {
    Ctx * c = (Ctx *) ud;
    bool is_topk  = strcmp(t->name, "selected_experts") == 0;
    bool is_slots = strcmp(t->name, "slots") == 0;
    if (ask) return is_topk || is_slots;           // force a sync after these two nodes only
    if (is_topk)  return on_topk(c, t);
    if (is_slots) return on_slots(c, t);
    return true;
}

// ---------------------------------------------------------------- one case

struct Env {
    ggml_backend_t        be    = nullptr;
    ggml_backend_sched_t  sched = nullptr;
    ggml_context *        ctx_w = nullptr;
    ggml_backend_buffer_t buf   = nullptr;
    ~Env() {
        if (sched) ggml_backend_sched_free(sched);
        if (buf)   ggml_backend_buffer_free(buf);
        if (ctx_w) ggml_free(ctx_w);
        if (be)    ggml_backend_free(be);
    }
};

static bool run_ubatch(Env & env, Ctx & c, const std::vector<std::vector<float>> & gate, int tok0, int nt) {
    c.nt = nt; c.tok0 = tok0; c.topk_done = c.slots_done = false;
    c.planned.clear();
    for (int t = 0; t < nt; t++) for (int r = 0; r < K; r++) c.planned.push_back(ROUTING[tok0 + t][r]);

    c.oracle.process(c.planned);
    c.expected.assign(K * nt, -1);
    if (!c.oracle.over)
        for (int i = 0; i < K * nt; i++) c.expected[i] = c.oracle.slot_of[c.planned[i]];

    // input activations: big positive value on the planned experts' dims, negative on the others
    std::vector<float> x((size_t) D * nt);
    Lcg r(777 + tok0);
    for (int t = 0; t < nt; t++) {
        float * xt = &x[(size_t) t * D];
        for (int e = 0; e < NE; e++) xt[e] = -1.0f - 0.01f * e;
        for (int k = 0; k < K; k++) xt[ROUTING[tok0 + t][k]] = (float)(4 - k);
        for (int i = NE; i < D; i++) xt[i] = 0.5f * r.next();
    }

    ggml_init_params ip = { ggml_tensor_overhead() * 64 + ggml_graph_overhead_custom(256, false) + 4096, nullptr, true };
    ggml_context * g = ggml_init(ip);
    ggml_tensor * gate_t = nullptr;
    for (ggml_tensor * t = ggml_get_first_tensor(env.ctx_w); t; t = ggml_get_next_tensor(env.ctx_w, t))
        if (strcmp(t->name, "gate") == 0) gate_t = t;

    ggml_tensor * cur    = ggml_new_tensor_2d(g, GGML_TYPE_F32, D, nt);
    ggml_set_name(cur, "cur"); ggml_set_input(cur);
    ggml_tensor * logits = ggml_mul_mat(g, gate_t, cur);                       // [NE, nt]
    ggml_set_name(logits, "logits"); ggml_set_output(logits);
    ggml_tensor * probs  = ggml_soft_max(g, logits);
    ggml_set_name(probs, "probs"); ggml_set_output(probs);
    ggml_tensor * order  = ggml_argsort(g, probs, GGML_SORT_ORDER_DESC);
    ggml_tensor * topk   = ggml_cont(g, ggml_view_2d(g, order, K, nt, order->nb[1], 0));
    ggml_set_name(topk, "selected_experts"); ggml_set_output(topk);
    ggml_tensor * rows   = ggml_get_rows(g, c.smap, ggml_reshape_1d(g, topk, K * nt));  // [1, K*nt]
    ggml_set_name(rows, "slots"); ggml_set_output(rows);
    ggml_tensor * slots2 = ggml_reshape_2d(g, rows, K, nt);
    ggml_tensor * out    = ggml_mul_mat_id(g, c.bank, ggml_reshape_3d(g, cur, D, 1, nt), slots2);  // [F, K, nt]
    ggml_set_name(out, "out"); ggml_set_output(out);

    ggml_cgraph * gf = ggml_new_graph_custom(g, 256, false);
    ggml_build_forward_expand(gf, out);

    ggml_backend_sched_reset(env.sched);
    bool ok = ggml_backend_sched_alloc_graph(env.sched, gf);
    if (!ok) { fail(&c, "SETUP", "sched alloc failed"); ggml_free(g); return false; }
    ggml_backend_tensor_set(cur, x.data(), 0, x.size() * sizeof(float));

    ggml_status st = ggml_backend_sched_graph_compute(env.sched, gf);
    ggml_backend_sched_synchronize(env.sched);

    if (c.failed || c.overcap) { ggml_free(g); return false; }
    if (!check(&c, st == GGML_STATUS_SUCCESS, "COMPUTE", "graph compute returned %d", (int) st)) { ggml_free(g); return false; }
    check(&c, c.topk_done && c.slots_done, "ORDER", "callbacks did not both run (topk=%d slots=%d)", c.topk_done, c.slots_done);

    // scalar reference: plain loops, FULL store weights, planned experts (does not use cache, bank or slots)
    std::vector<float> g_logits((size_t) NE * nt), g_probs((size_t) NE * nt), g_out((size_t) F * K * nt);
    ggml_backend_tensor_get(logits, g_logits.data(), 0, g_logits.size() * sizeof(float));
    ggml_backend_tensor_get(probs,  g_probs.data(),  0, g_probs.size()  * sizeof(float));
    ggml_backend_tensor_get(out,    g_out.data(),    0, g_out.size()    * sizeof(float));
    ggml_free(g);

    const float bump = c.mode == M_REF ? 0.05f : 0.0f;
    for (int t = 0; t < nt && !c.failed; t++) {
        const float * xt = &x[(size_t) t * D];
        double lg[NE], mx = -1e30, sum = 0;
        for (int e = 0; e < NE; e++) {
            lg[e] = 0;
            for (int i = 0; i < D; i++) lg[e] += (double) gate[e][i] * xt[i];
            mx = std::max(mx, lg[e]);
        }
        for (int e = 0; e < NE; e++) sum += std::exp(lg[e] - mx);
        for (int e = 0; e < NE; e++) {
            double p = std::exp(lg[e] - mx) / sum;
            check(&c, std::fabs(lg[e] - g_logits[(size_t) t * NE + e]) < 1e-4, "LOGITS", "tok %d expert %d: %.6f vs %.6f", tok0 + t, e, g_logits[(size_t) t * NE + e], lg[e]);
            check(&c, std::fabs(p - g_probs[(size_t) t * NE + e]) < 1e-5, "PROBS", "tok %d expert %d: %.6f vs %.6f", tok0 + t, e, g_probs[(size_t) t * NE + e], p);
        }
        for (int k = 0; k < K && !c.failed; k++) {
            const std::vector<float> & w = (*c.store)[ROUTING[tok0 + t][k]];
            for (int o = 0; o < F; o++) {
                double ref = 0;
                for (int i = 0; i < D; i++) ref += (double) w[(size_t) o * D + i] * xt[i];
                ref += bump;
                float got = g_out[(size_t) o + F * (k + (size_t) K * t)];
                if (!check(&c, std::fabs(ref - got) < 1e-3 + 1e-5 * std::fabs(ref), "OUTPUT",
                           "tok %d rank %d (expert %d) out[%d]: got %.5f, reference %.5f", tok0 + t, k, ROUTING[tok0 + t][k], o, got, ref)) break;
            }
        }
    }
    return !c.failed;
}

static int run_case(const char * name, Mode mode, const std::vector<std::vector<int>> & ubatches /* {tok0, nt} */, bool expect_over) {
    printf("=== case %s (mode=%s)\n", name, MODE_NAMES[mode]);
    static const std::vector<std::vector<float>> store = make_store();

    Env env;
    env.be = ggml_backend_cpu_init();
    env.sched = ggml_backend_sched_new(&env.be, nullptr, 1, 256, false, false);
    ggml_init_params ip = { ggml_tensor_overhead() * 8, nullptr, true };
    env.ctx_w = ggml_init(ip);
    ggml_tensor * gate_t = ggml_new_tensor_2d(env.ctx_w, GGML_TYPE_F32, D, NE);
    ggml_tensor * smap   = ggml_new_tensor_2d(env.ctx_w, GGML_TYPE_I32, 1, NE);
    ggml_tensor * bank   = ggml_new_tensor_3d(env.ctx_w, GGML_TYPE_F32, D, F, NS);
    ggml_set_name(gate_t, "gate"); ggml_set_name(smap, "slot_map"); ggml_set_name(bank, "bank");
    env.buf = ggml_backend_alloc_ctx_tensors(env.ctx_w, env.be);

    // gate: one-hot on dim e + small noise
    Lcg r(99);
    std::vector<std::vector<float>> gate(NE, std::vector<float>(D));
    std::vector<float> gate_flat((size_t) NE * D);
    for (int e = 0; e < NE; e++)
        for (int i = 0; i < D; i++) {
            gate[e][i] = (i == e ? 1.0f : 0.0f) + 0.002f * r.next();
            gate_flat[(size_t) e * D + i] = gate[e][i];
        }
    ggml_backend_tensor_set(gate_t, gate_flat.data(), 0, gate_flat.size() * sizeof(float));
    std::vector<int32_t> zeros(NE, 0);
    ggml_backend_tensor_set(smap, zeros.data(), 0, zeros.size() * sizeof(int32_t));
    std::vector<float> poison((size_t) D * F * NS, -7.0f);  // a bank nobody filled must not look valid
    ggml_backend_tensor_set(bank, poison.data(), 0, poison.size() * sizeof(float));

    Ctx c;
    c.mode = mode; c.store = &store; c.bank = bank; c.smap = smap;
    ggml_backend_sched_set_eval_callback(env.sched, eval_cb, &c);

    bool ok = true;
    for (auto & u : ubatches) {
        ok = run_ubatch(env, c, gate, u[0], u[1]);
        if (!ok) break;
    }

    if (expect_over) {
        printf("%s\n", c.overcap && !c.failed ? "over-capacity refusal observed (expected)" : "over-capacity NOT refused");
        check(&c, c.overcap && !c.failed, "OVERCAP", "ubatch with more unique experts than slots was not refused");
        check(&c, c.oracle.over, "OVERCAP", "oracle did not see over-capacity");
        return c.failed ? 1 : 0;
    }
    if (ok) {
        check(&c, c.cache.hits == c.oracle.hits && c.cache.misses == c.oracle.misses && c.cache.evictions == c.oracle.evictions,
              "COUNTERS", "cache h/m/e = %d/%d/%d, oracle %d/%d/%d", c.cache.hits, c.cache.misses, c.cache.evictions,
              c.oracle.hits, c.oracle.misses, c.oracle.evictions);
        if (!strcmp(name, "seq"))   // literal expectation for the canonical routing, 8 slots, one token at a time
            check(&c, c.oracle.misses == 12 && c.oracle.hits == 4 && c.oracle.evictions == 4, "COUNTERS",
                  "oracle h/m/e = %d/%d/%d, expected 4/12/4", c.oracle.hits, c.oracle.misses, c.oracle.evictions);
        if (!strcmp(name, "batch"))
            check(&c, c.oracle.misses == 8 && c.oracle.hits == 0 && c.oracle.evictions == 0, "COUNTERS",
                  "oracle h/m/e = %d/%d/%d, expected 0/8/0", c.oracle.hits, c.oracle.misses, c.oracle.evictions);
    }
    printf("case %s: checks=%d hits=%d misses=%d evictions=%d %s\n", name, c.checks, c.cache.hits, c.cache.misses, c.cache.evictions,
           c.failed ? "FAILED" : "ok");
    if (!c.failed && c.checks == 0) return 4;
    return c.failed ? 1 : 0;
}

int main(int argc, char ** argv) {
    std::string cs = "all";
    Mode mode = M_NONE;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a.rfind("--case=", 0) == 0) cs = a.substr(7);
        else if (a.rfind("--mutate=", 0) == 0) {
            std::string m = a.substr(9);
            bool found = false;
            for (int k = 1; k <= M_REF; k++) if (m == MODE_NAMES[k]) { mode = (Mode) k; found = true; }
            if (!found) { fprintf(stderr, "unknown mutation '%s'\n", m.c_str()); return 2; }
        } else { fprintf(stderr, "unknown arg '%s'\n", a.c_str()); return 2; }
    }
    int rc = 0;
    if (cs == "batch" || cs == "all") rc = run_case("batch", mode, {{0, 2}}, false);
    if (rc == 0 && (cs == "seq"   || cs == "all")) rc = run_case("seq", mode, {{0, 1}, {1, 1}, {2, 1}, {3, 1}}, false);
    if (rc == 0 && (cs == "over"  || cs == "all")) rc = run_case("over", mode, {{0, 3}}, true);
    if (cs != "batch" && cs != "seq" && cs != "over" && cs != "all") { fprintf(stderr, "unknown case '%s'\n", cs.c_str()); return 2; }
    if (mode != M_NONE && rc == 0) { printf("MUTATION NOT DETECTED (mode=%s)\n", MODE_NAMES[mode]); return 3; }
    if (rc == 0) printf("ALL CHECKS PASSED\n");
    return rc;
}
