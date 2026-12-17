// test-moe-bank-budget.cpp
//
// MoE bank memory accounting: buffer classification and preflight arithmetic.
//
// The bank preflight used to count every model buffer as fixed memory, including
// file-backed mmap buffers. That refused a bank that fits, because the lazy PLE
// mapping alone can be larger than RAM while staying reclaimable.
//
// This test covers the pure parts: how a buffer is classified from its allocation
// path, and how the slot count follows the budget.
//
// Exit: 0 all checks passed, 1 a check failed.

#include "llama-moe-bank-budget.h"

#include <cstdint>
#include <cstdio>

static int n_checks = 0;
static int n_failed = 0;

#define CHECK(cond) do { \
    n_checks++; \
    if (!(cond)) { \
        n_failed++; \
        printf("CHECK FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond); \
    } \
} while (0)

static size_t mib(size_t n) {
    return n * 1024 * 1024;
}

// a host allocation that stays resident, e.g. --load-mode none
static void test_anon() {
    CHECK(llama_model_buffer_kind_of(false, true,  false, false) == llama_model_buffer_kind::anon);
    CHECK(llama_model_buffer_kind_of(false, true,  true,  false) == llama_model_buffer_kind::anon);
    CHECK(llama_model_buffer_kind_of(false, false, false, false) == llama_model_buffer_kind::anon);
    CHECK(llama_model_buffer_kind_of(false, false, false, true ) == llama_model_buffer_kind::anon);

    // anonymous buffers are never excluded, whatever else is set
    llama_moe_bank_memory mem;
    mem.anon = mib(400);
    CHECK(mem.fixed() == mib(400));
}

// an ordinary mmap buffer is reclaimable, but must not be counted as anonymous
static void test_mapped() {
    CHECK(llama_model_buffer_kind_of(true, true, false, false) == llama_model_buffer_kind::mapped);

    llama_moe_bank_memory mem;
    mem.anon   = mib(400);
    mem.mapped = mib(1800);
    CHECK(mem.fixed() == mib(400));
}

// the lazy PLE mapping is its own class, not an ordinary mapping
static void test_lazy() {
    CHECK(llama_model_buffer_kind_of(true, true, true, false) == llama_model_buffer_kind::lazy);

    llama_moe_bank_memory mem;
    mem.anon = mib(400);
    mem.lazy = mib(13000);
    CHECK(mem.fixed() == mib(400));
}

// a mapping that is pinned or not on the host cannot be assumed reclaimable
static void test_other() {
    CHECK(llama_model_buffer_kind_of(true, false, false, false) == llama_model_buffer_kind::other);
    CHECK(llama_model_buffer_kind_of(true, false, true,  false) == llama_model_buffer_kind::other);
    CHECK(llama_model_buffer_kind_of(true, true,  false, true ) == llama_model_buffer_kind::other);
    CHECK(llama_model_buffer_kind_of(true, true,  true,  true ) == llama_model_buffer_kind::other);

    llama_moe_bank_memory mem;
    mem.anon  = mib(400);
    mem.other = mib(900);
    CHECK(mem.fixed() == mib(1300));
}

// with no mapping at all the estimate must equal the sum of every buffer, as before
static void test_no_mapping_keeps_old_accounting() {
    llama_moe_bank_memory mem;
    mem.anon    = mib(1500);
    mem.other   = mib(100);
    mem.kv      = mib(200);
    mem.compute = mib(300);
    mem.scratch = mib(160);
    mem.staging = mib(4);
    CHECK(mem.mapped == 0);
    CHECK(mem.lazy   == 0);
    CHECK(mem.fixed() == mib(1500 + 100 + 200 + 300 + 160 + 4));
}

static void test_slot_selection() {
    llama_moe_bank_budget b;
    b.mem.anon  = mib(400);
    b.mem.kv    = mib(200);
    b.per_slot  = mib(72);
    b.n_expert  = 256;
    b.avail     = mib(3584);
    b.margin    = mib(250);

    // usable 3334, fixed 600, room for 37.9 slots
    CHECK(b.usable() == mib(3334));
    CHECK(b.select_slots() == 37);

    // an explicit bank is judged against the same budget
    b.bank = mib(72) * 8;
    CHECK(b.needed() == mib(600 + 576));
    CHECK(b.fits());

    b.bank = mib(72) * 40;
    CHECK(!b.fits());

    // never more slots than there are experts
    b.mem.anon = 0;
    b.mem.kv   = 0;
    b.bank     = 0;
    b.per_slot = mib(1);
    CHECK(b.select_slots() == 256);
}

// not enough memory still refuses, including when the fixed part alone is too big
static void test_refusal() {
    llama_moe_bank_budget b;
    b.mem.anon = mib(3400);
    b.per_slot = mib(72);
    b.n_expert = 256;
    b.avail    = mib(3584);
    b.margin   = mib(250);
    CHECK(b.select_slots() == 0);
    CHECK(!b.fits());

    b.bank = mib(72) * 8;
    CHECK(!b.fits());

    // no usable memory at all
    b.avail  = mib(200);
    b.margin = mib(250);
    CHECK(b.usable() == 0);
    CHECK(b.select_slots() == 0);
    CHECK(!b.fits());
}

// the Qwen4-35B-A3B run: 8 slots, a 3.5 GiB cap, and a 13 GiB lazy PLE mapping
static void test_qwen4_run() {
    llama_moe_bank_memory mem;
    mem.anon    = mib(1);      // small host tensors
    mem.mapped  = mib(1837);   // dense weights, file-backed
    mem.lazy    = mib(13428);  // per-layer token embedding table, on demand
    mem.kv      = mib(270);    // KV cache plus compute buffers
    mem.scratch = mib(161);
    mem.staging = mib(4);

    llama_moe_bank_budget b;
    b.mem      = mem;
    b.bank     = mib(581);
    b.per_slot = mib(581)/8;
    b.n_expert = 256;
    b.avail    = mib(3584);
    b.margin   = mib(250);

    // only the non-reclaimable part is fixed: 436 MiB, not 15.7 GiB
    CHECK(b.mem.fixed() == mib(1 + 270 + 161 + 4));
    CHECK(b.fits());
    CHECK(b.select_slots() >= 8);

    // counting the mappings as fixed is what refused the run before
    llama_moe_bank_budget old = b;
    old.mem.anon = b.mem.fixed() + b.mem.mapped + b.mem.lazy;
    old.mem.mapped = 0;
    old.mem.lazy   = 0;
    CHECK(!old.fits());
    CHECK(old.select_slots() == 0);
}

// the actual failing run: MemAvailable already excludes the resident part, so it must not be counted again
static void test_memavailable_not_double_counted() {
    llama_moe_bank_memory mem;
    mem.anon    = mib(2939);   // resident host tensors
    mem.mapped  = mib(1837);   // dense weights, file-backed
    mem.lazy    = mib(13428);  // per-layer token embedding table, on demand
    mem.kv      = mib(125);
    mem.compute = mib(11);
    mem.scratch = mib(257);
    mem.staging = mib(3);

    llama_moe_bank_budget b;
    b.mem      = mem;
    b.bank     = mib(1832);    // 24 slots
    b.per_slot = mib(1832)/24;
    b.n_expert = 256;
    b.avail    = mib(2547);    // MemAvailable
    b.margin   = mib(250);

    // only what is allocated but not written yet is still to come
    b.avail_is_limit = false;
    CHECK(b.needed() == mib(1832 + 257 + 3));
    CHECK(b.fits());
    CHECK(b.select_slots() >= 24);

    // a cgroup limit counts the resident part, as before
    b.avail_is_limit = true;
    CHECK(b.needed() == mib(2939 + 125 + 11 + 257 + 3 + 1832));
    CHECK(!b.fits());
    CHECK(b.select_slots() == 0);
}

// the device copy of the scratch for GPU prefill is not reclaimable, it takes RAM like the bank
static void test_gpu_scratch() {
    llama_moe_bank_budget b;
    b.mem.anon    = mib(400);
    b.mem.scratch = mib(160);
    b.mem.staging = mib(3);
    b.per_slot    = mib(72);
    b.n_expert    = 256;
    b.avail       = mib(3584);
    b.margin      = mib(250);

    // usable 3334, no device copy: room for 38 slots
    CHECK(b.mem.fixed() == mib(563));
    CHECK(b.select_slots() == 38);

    // a 256 MiB device copy leaves room for fewer slots
    b.mem.gpu = mib(256);
    CHECK(b.mem.fixed() == mib(819));
    CHECK(b.select_slots() == 34);

    // it is allocated with the bank, so it counts as pending against MemAvailable
    b.avail_is_limit = false;
    CHECK(b.needed() == mib(160 + 3 + 256));
    b.bank = mib(72)*8;
    CHECK(b.needed() == mib(72*8 + 160 + 3 + 256));

    // and it counts as fixed against a cgroup limit, where the resident part counts too
    b.avail_is_limit = true;
    b.bank = 0;
    CHECK(b.needed() == mib(400 + 160 + 3 + 256));
}

int main() {
    test_anon();
    test_mapped();
    test_lazy();
    test_other();
    test_no_mapping_keeps_old_accounting();
    test_slot_selection();
    test_refusal();
    test_qwen4_run();
    test_memavailable_not_double_counted();
    test_gpu_scratch();

    printf("checks=%d failed=%d\n", n_checks, n_failed);
    if (n_failed != 0) {
        return 1;
    }
    printf("ALL CHECKS PASSED\n");
    return 0;
}
