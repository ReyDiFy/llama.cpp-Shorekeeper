# MoE bank tests

Checks for `llama_context_params::moe_bank_slots` and `moe_bank_budget_mib`.

Two tiers:

- `--tier fast`: synthetic fixtures only, no real model needed.
- `--tier slow`: the real gpt-oss-20b MXFP4 oracle on t01/t02/t03 against cached
  flag-off logits, plus timings, the Phase 06 expert index and sanitizer runs.

Use the dispatcher or a single script:

```sh
# fast, synthetic fixtures only
WORK_DIR=/path/on/odirect/fs QUANTIZE_BIN=build-release/bin/llama-quantize \
  bash tests/moe-bank/run_tier.sh --tier fast

# slow, real model
GPTOSS_MODEL=/path/to/gpt-oss-20b-MXFP4.gguf PROMPTS_DIR=/path/to/prompts \
  bash tests/moe-bank/run_tier.sh --tier slow

# slow, under ASan/UBSan
GPTOSS_MODEL=... PROMPTS_DIR=... SANITIZER_TRACE_BIN=build-sanitize/bin/moe_bank_trace \
  bash tests/moe-bank/run_tier.sh --tier slow --sanitizer
```

`WORK_DIR` must support `O_DIRECT`; `/tmp` is often tmpfs and fails at bank open.

## Fast scripts

- `verify_moe_bank.sh`: fault injection. Each injected fault must change the
  logits, or stop the run with its own error. Also checks that explicit
  `moe_bank_slots` wins over `moe_bank_budget_mib` and that fewer slots than
  `n_expert_used` is refused. Needs the test build.
- `verify_moe_bank_layouts.sh`: builds a merged gate_up fixture and a gate-less
  fixture, then checks flag-on logits against flag-off logits byte for byte.
- `verify_moe_bank_mxfp4.sh`: quantizes both fixtures to MXFP4_MOE, checks
  flag-on logits against flag-off logits, and checks that the `no-mxfp4`
  mutation is refused with the type message.
- `verify_moe_bank_q5k.sh`: quantizes the merged fixture to Q5_K, splits it
  into three shards, and checks the expert index and the flag-on logits
  against flag-off across all shards. Refused Q5_K experts used to fail here
  with the type message.
- `verify_moe_bank_init.sh`: checks the init-time refusals (expert tensor
  override, A12, A14) and the mutation that removes each one.
- `verify_moe_bank_staging.sh`: builds a 1-layer fixture whose expert slab is
  larger than 2 MiB, checks the staging covers it, and checks that the 2 MiB
  mutation is refused with its own message.
- `moe_bank_lru_oracle.py`: replays a recorded top-k through the documented
  per-layer LRU rule and compares the counters with the bank log.
- `test_moe_bank_lru_oracle.sh`: synthetic-trace test for the prefill rule in
  the replay. No model needed; the `--skip-prefill-decode` mutation must make
  the replay disagree with the bank.
- `moe_bank_slot_bytes.py`: compares every dumped resident slot with the expert
  bytes at the tensor offsets in the GGUF file.

## Slow script

`verify_moe_bank_slow.sh` needs `GPTOSS_MODEL` and `PROMPTS_DIR`. For each of
`t01`, `t02`, `t03` it reuses a cached flag-off reference of the logits and
requires the bank logits to match it byte for byte. Timings are measured every
run and are not cached. It also runs S=4 and S=8 explicitly (both must accept)
and checks the budget field: 4096 MiB selects 4 slots per layer, 5120 MiB
selects 7, 5376 MiB selects 8, and 3584 MiB is refused. All budget checks keep
a safety margin of 250 MiB or 5% of the cap, whichever is larger. The
`no-preflight` test mutation removes that refusal. It also runs the Phase 06
expert-index test (`tests/verify-moe-expert-index.sh`) against the real model
and the facts file.

The cache lives in `~/moe-ssd-bench/refs/` and is keyed by the model SHA-256,
the prompt id, the prompt file SHA-256, the token counts and the repack
setting. A missing entry is computed once. See `ref_cache.sh`.

The preflight reads `/proc/self/cgroup` and uses the smallest numeric
`memory.max` of the process cgroup and its ancestors; it falls back to
`MemAvailable` only when none of them is numeric.

## Builds

The default build is enough for the logits reference:

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release --target llama moe_bank_trace -j
```

The fault injection points and the `no-preflight` mutation are compiled out
unless the option is on:

```sh
cmake -S . -B build-banktest -DCMAKE_BUILD_TYPE=Release -DLLAMA_MOE_BANK_TESTING=ON -DLLAMA_BUILD_TESTS=ON
cmake --build build-banktest --target llama moe_bank_trace -j
```

Both builds carry the `moe_bank_trace` target from
`tests/moe-bank/moe_bank_trace.cpp`. The scripts default to
`build-release/bin/moe_bank_trace` and `build-banktest/bin/moe_bank_trace` and
accept `TRACE_BIN`, `TRACE_TEST_BIN` and `SANITIZER_TRACE_BIN` as overrides.

The harness sizes its trace records from the model metadata
(`<arch>.expert_count`, `<arch>.expert_used_count`), so it works with any MoE
GGUF and needs no dimension override.

## Outside this repository

- `gpt-oss-20b-MXFP4.gguf` and a prompt manifest with t01, t02, t03 for the
  slow tier.
- `QUANTIZE_BIN`, the `llama-quantize` of the normal build, for the fixture
  checks.
- `model_facts_gptoss_mxfp4.json` for the expert index cross-check; set
  `GPTOSS_FACTS` or pass `--facts`.
- A model with the same tensor naming (`blk.N.ffn_{up,gate,down}_exps.weight`)
  for the slot byte compare; the dump stores a kind index, and the script maps
  it back to those four names.

`moe_bank_slot_bytes.py` finds `gguf-py` from the repository root, or from
`REPO=/path/to/llama.cpp`.
