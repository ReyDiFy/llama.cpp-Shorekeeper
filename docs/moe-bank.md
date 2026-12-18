# MoE bank

The MoE bank keeps a fixed number of recent expert slabs per layer in host memory for models whose expert tensors stay in the model file. Enable it with `--moe-bank-slots N` or `--moe-bank-budget-mib N`; both require `--moe-experts-ondisk`. Misses are read through the direct-I/O expert reader, so the bank needs no separate expert cache.

## CPU configuration

Recommended single-sequence configuration for a model that does not fit in RAM:

```sh
llama-server -m model.gguf \
  -c 2048 -np 1 -t 4 -tb 8 -b 64 -ub 64 \
  --load-mode mmap --no-repack -ngl 0 --no-kv-offload \
  -ctk q4_0 -ctv q4_0 -fa on \
  --moe-experts-ondisk --moe-bank-slots 16 \
  --jinja --lazy-mode on
```

- `--load-mode mmap` is explicit. It keeps the non-expert tensors mapped and leaves the expert slabs in the model file for the bank reader.
- Keep `-ngl 0`. The bank is a CPU path.
- `-ub 64` is the preferred prefill setting. `-ub 32` is not a lower-memory setting: the scratch already reaches its 256-expert cap at ubatch 32 and stays at 1026 MiB for both. If prefill memory must be lower, `-ub 24` uses 769.5 MiB of scratch and measured 1.57x in the Stage 2 sweep; `-ub 16` uses 513 MiB and measured 1.35x.
- `--moe-bank-slots 16` is the largest slot count with a usable margin on a 7.26 GiB machine. Use 12 slots for an effectively swap-free run, or 8 slots if memory is tighter.

## Measured baseline

Renoir APU, 7.26 GiB RAM, 35B-A3B Q4_K_M model, 40 bank layers, 256 experts, top-8, 19.88 GiB of expert data. Prompt p480 is 500 tokens; decode is greedy for 256 tokens after that prompt.

| Configuration | Prefill | Speedup vs ubatch 8 | Decode | Peak used | Min MemAvailable | VmSwap |
|---|---|---|---|---|---|---|
| ubatch 8, 16 slots | 311.5 ms/tok | 1.00x | - | - | - | - |
| ubatch 16, 16 slots | 229.9 ms/tok | 1.35x | - | 3090 MiB | 4173 MiB | 0 |
| ubatch 32, 16 slots | 153.9 ms/tok | 2.03x | - | 3270 MiB | 3993 MiB | 0 |
| ubatch 64, 16 slots | 96.0 ms/tok | 3.24x | 427.8 ms/tok (2.34 tok/s) | 4357 MiB | 2906 MiB | 61 MiB |
| ubatch 64, 12 slots | 97.2 ms/tok | 3.20x | 476.9 ms/tok (2.10 tok/s) | 4041 MiB | 3222 MiB | 1 MiB |
| ubatch 64, 8 slots | 97.1 ms/tok | 3.21x | 528.9 ms/tok (1.89 tok/s) | 3846 MiB | 3417 MiB | 0 |
| ubatch 64, 24 slots | - | - | 454.2 ms/tok (32-token run) | 4617 MiB | 2646 MiB | 415 MiB |

The 24-slot row is from a 32-token decode run and already swaps heavily; it was not selected. The 16-slot row keeps the 61 MiB prefill high-water mark during decode, without growth. An earlier run under a heavier desktop load reached 367 MiB of zram swap at 16 slots but still completed without a decode stall.

The bank scratch is 256.5 MiB at ubatch 8, 513 MiB at 16, 769.5 MiB at 24 and 1026 MiB at 32 and above. A 1026 MiB scratch is the default for `llama-server`, whose default ubatch is 512.

Prefill is dominated by direct-I/O fill: at ubatch 64 the p480 run reads 44.6 GiB over 312 fills in about 38.5 s of a 48.5 s prefill. At ubatch 32 it reads 74.9 GiB over 624 fills, and at ubatch 16 it reads 115.2 GiB over 1248 fills. This is why ubatch aggregation, not GPU offload, is the useful optimization.

## GPU prefill history

An experimental GPU prefill path was removed after it measured slower than the CPU bank: at ubatch 64, `-ngl 4` was a 0.4% prefill tie, `-ngl 8` was 1.0% slower and `-ngl 16` was 3.1% slower, each with about a 6% decode cost and 1.4 to 1.9 GiB of additional GTT. At ubatch 32 the GPU path was 8.9 to 16.1% slower. The code remains only in commit `89c3d1997`; the current tree has no GPU prefill path, no prefill-only offload and no GPU-resident expert bank.

## Numerical baseline

The CPU bank is bitwise identical to CPU-only execution at a fixed ubatch. Across ubatches the model is not bitwise stable: on a 25-token prompt, ubatch 8 and ubatch 64 chose different first tokens (561 vs 353) and agreed on 1 of 64 generated tokens, while 120- and 480-token prompts agreed on 64 of 64. Logit differences were max 2.19 to 2.64 and mean 0.28 to 0.39. This is a property of the sparse indexer and top-8 routing, not of the bank.
