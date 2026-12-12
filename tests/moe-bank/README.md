# MoE bank tests (Phase 07 Stage 1)

Seven checks for `llama_context_params::moe_bank_slots`:

- `verify_moe_bank.sh`: fault injection. Each injected fault must change the
  logits, or stop the run with its own error. Needs the test build.
- `verify_moe_bank_layouts.sh`: builds a merged gate_up fixture and a gate-less
  fixture, then checks flag-on logits against flag-off logits byte for byte.
- `verify_moe_bank_mxfp4.sh`: quantizes both fixtures to MXFP4_MOE, checks
  flag-on logits against flag-off logits, and checks that the `no-mxfp4`
  mutation is refused with the type message.
- `verify_moe_bank_init.sh`: checks the init-time refusals (expert tensor
  override, A12, A14) and the mutation that removes each one.
- `verify_moe_bank_staging.sh`: builds a 1-layer fixture whose expert slab is
  larger than 2 MiB, checks the staging covers it, and checks that the 2 MiB
  mutation is refused with its own message.
- `moe_bank_lru_oracle.py`: replays a recorded top-k through the documented
  per-layer LRU rule and compares the counters with the bank log.
- `moe_bank_slot_bytes.py`: compares every dumped resident slot with the expert
  bytes at the tensor offsets in the GGUF file.

## Builds

The default build is enough for the logits reference:

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release --target llama -j
```

The fault injection points are compiled out unless the option is on:

```sh
cmake -S . -B build-banktest -DCMAKE_BUILD_TYPE=Release -DLLAMA_MOE_BANK_TESTING=ON
cmake --build build-banktest --target llama -j
```

`verify_moe_bank.sh` also needs two `olmoe_trace` binaries, one linked against
each build. The harness source is outside this repository; see the note below.

## Run

```sh
MODEL_GGUF=/path/to/moe.gguf \
PROMPTS_DIR=/path/to/prompts \
TRACE_BIN=/path/to/olmoe_trace \
TRACE_TEST_BIN=/path/to/olmoe_trace_banktest \
bash tests/moe-bank/verify_moe_bank.sh
```

The script runs the clean bank, then each mutation, in `WORK_DIR` (default
`$TMPDIR/moe-bank.$$`). It exits 0 only if all eight checks pass.

Layout check:

```sh
WORK_DIR=/path/on/odirect/fs \
TRACE_BIN=/path/to/olmoe_trace \
TRACE_TEST_BIN=/path/to/olmoe_trace_banktest \
QUANTIZE_BIN=build-release/bin/llama-quantize \
bash tests/moe-bank/verify_moe_bank_layouts.sh
```

The script writes two small GGUFs with 4 layers, 8 experts and top-2, then
runs them with 1 and 2 threads, S = 2 and 8, and with and without the bank.
`WORK_DIR` must support O_DIRECT; `/tmp` is often tmpfs and fails at bank open.
The harness needs `--any-dims` for these files, since it otherwise accepts only
the OLMoE dimensions. The fixture has no trailing bytes, so the read of the last
expert rounds up past EOF and must still succeed.

MXFP4 check:

```sh
WORK_DIR=/path/on/odirect/fs \
TRACE_BIN=/path/to/olmoe_trace \
TRACE_TEST_BIN=/path/to/olmoe_trace_banktest \
QUANTIZE_BIN=build-release/bin/llama-quantize \
bash tests/moe-bank/verify_moe_bank_mxfp4.sh
```

The script quantizes the same two fixtures to MXFP4_MOE, so the expert tensors
are MXFP4 with a 32-element block. It runs the same thread and slot matrix as
the layout check, verifies the bank sizes on the merged file, and then runs the
`no-mxfp4` mutation, which must refuse the file at init with the type message.

Staging size check:

```sh
WORK_DIR=/path/on/odirect/fs \
TRACE_TEST_BIN=/path/to/olmoe_trace_banktest \
QUANTIZE_BIN=build-release/bin/llama-quantize \
bash tests/moe-bank/verify_moe_bank_staging.sh
```

The script builds a 1-layer/8-expert/top-2 fixture with a 2.25 MiB expert slab.
The clean run must log a staging size at least as large as the slab; the
`staging-2mib` mutation restores 2 MiB and must be refused with its own message.

Init refusal check:

```sh
WORK_DIR=/path/on/odirect/fs \
TRACE_BIN=/path/to/olmoe_trace \
TRACE_TEST_BIN=/path/to/olmoe_trace_banktest \
QUANTIZE_BIN=build-release/bin/llama-quantize \
bash tests/moe-bank/verify_moe_bank_init.sh
```

The script builds one merged gate_up fixture, then runs each refusal with the
normal build and each matching mutation with the test build. A mutation run
must finish and produce the same logits as the reference run. It needs a harness
with `--override-tensor PATTERN` and `--check-lora`.

LRU oracle: run a trace with `olmoe_trace --mode trace`, then:

```sh
python3 tests/moe-bank/moe_bank_lru_oracle.py bank_trace bank_trace.log <n_expert> <n_layer> <n_slots>
```

Slot bytes: dump the slots from the test build, then compare:

```sh
LLAMA_MOE_BANK_TEST_MODE=dump LLAMA_MOE_BANK_DUMP_DIR=/tmp/dump \
  olmoe_trace_banktest ... --moe-bank-slots 8 --repack off
python3 tests/moe-bank/moe_bank_slot_bytes.py /path/to/moe.gguf /tmp/dump
```

The dump is written when the test-build context is destroyed, so the run must
exit normally.

## Outside this repository

- `olmoe_trace.cpp`, the benchmark and trace harness. It sets
  `moe_bank_slots`, `moe_experts_ondisk` and `use_extra_bufts`, and writes the
  logits and trace files the scripts read. Without it the scripts cannot run.
- A q4_K/q6_K MoE GGUF and a prompt directory. The tests were run on
  OLMoE-1B-7B-0924 Q4_K_M with 16 layers and 64 experts.
- `model_facts_olmoe.json` for the Phase 04 byte-exact case.
- A model with the same tensor naming (`blk.N.ffn_{up,gate,down}_exps.weight`)
  for the slot byte compare; the dump stores a kind index, and the script maps
  it back to those four names.

`moe_bank_slot_bytes.py` finds `gguf-py` from the repository root, or from
`REPO=/path/to/llama.cpp`.
