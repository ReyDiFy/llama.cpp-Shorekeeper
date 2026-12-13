#!/usr/bin/env bash
# Phase 06 verify: expert index and metadata-only expert loading.
#
# Usage:
#   bash verify-moe-expert-index.sh <test-binary> <model.gguf> <facts.json> [<harness>] [--with-model]
#
# Default run uses GGUF metadata only: no model load, no weight bytes read.
# --with-model adds the loader/harness checks that need a full model load.
# Exit 0 only if every expected check holds.

set -u
REPO="${REPO:-$(cd "$(dirname "$0")/.." && pwd)}"
BIN="${1:?test binary}"
MODEL="${2:-${GPTOSS_MODEL:-}}"
: "${MODEL:?pass a model gguf or set GPTOSS_MODEL}"
FACTS="${3:-${GPTOSS_FACTS:-}}"
: "${FACTS:?pass a facts json or set GPTOSS_FACTS}"
HARNESS="${4:-}"
WITH_MODEL=0
for a in "$@"; do
    if [ "$a" = "--with-model" ]; then WITH_MODEL=1; fi
done

WORK="${TMPDIR:-/tmp/opencode}/verify-moe-expert-index.$$"
mkdir -p "$WORK"
LOG="${LOG:-verify-moe-expert-index.log}"
: > "$LOG"
FAILS=0

BUILD_DIR="${BUILD_DIR:-$REPO/build-release}"
case "$BUILD_DIR" in
    /*) ;;
    *) BUILD_DIR="$REPO/$BUILD_DIR" ;;
esac
if [ -f "$BUILD_DIR/CMakeCache.txt" ]; then
    cmake --build "$BUILD_DIR" --target test-moe-expert-index -j"$(nproc)" >> "$LOG" 2>&1
    { echo "### build"; grep -m1 'CMAKE_BUILD_TYPE:' "$BUILD_DIR/CMakeCache.txt"; \
      ls -l --time-style=full-iso "$REPO/tests/test-moe-expert-index.cpp" "$BIN" 2>/dev/null; echo; } >> "$LOG"
fi

run() { # name expected_exit regex args...
    local name=$1 want=$2 rx=$3; shift 3
    local out rc
    out=$("$BIN" "$@" 2>&1); rc=$?
    { echo "### $name  (args: $*)  exit=$rc"; echo "$out"; echo; } >> "$LOG"
    if [ "$rc" -ne "$want" ]; then
        echo "FAIL $name: exit $rc, wanted $want"; FAILS=$((FAILS+1)); return
    fi
    if ! grep -Eq "$rx" <<<"$out"; then
        echo "FAIL $name: output lacks /$rx/"; FAILS=$((FAILS+1)); return
    fi
    echo "ok   $name"
}

echo "work=$WORK"

# --- metadata only ---
run unit            0 'RESULT PASS'                              --case=unit
run facts           0 'RESULT PASS'                              --case=facts --model="$MODEL" --facts="$FACTS" --dump-index="$WORK/facts_index.txt"
run facts-mut-offset 1 'FAIL facts: offset'                      --case=facts --model="$MODEL" --facts="$FACTS" --mutate=offset
run bytes-limit     0 'compared=8 entries=8'                     --case=bytes --index="$WORK/facts_index.txt" --limit=8
run bytes-mut-offset 1 'FAIL bytes: mismatch'                    --case=bytes --index="$WORK/facts_index.txt" --limit=8 --mutate=offset
# an entry that points at a shard not in the dump must be rejected by the byte test
awk 'BEGIN{done=0} /^ENTRY / && !done { $5=7; done=1 } { print }' "$WORK/facts_index.txt" > "$WORK/bad_shard_index.txt"
run bytes-bad-shard 1 'bad of'                                   --case=bytes --index="$WORK/bad_shard_index.txt" --limit=8

EXPECTED_ENTRIES=$(python3 - "$FACTS" <<'EOF'
import json, sys
with open(sys.argv[1]) as f:
    d = json.load(f)
print(len(d["expert_tensors"]) * int(d["hparams"]["n_expert"]))
EOF
)
if [ -z "$EXPECTED_ENTRIES" ]; then
    echo "FAIL facts dump: cannot derive the expected entry count from $FACTS"
    FAILS=$((FAILS+1))
elif [ "$(grep -c '^ENTRY ' "$WORK/facts_index.txt")" != "$EXPECTED_ENTRIES" ]; then
    echo "FAIL facts dump: expected $EXPECTED_ENTRIES entries"
    FAILS=$((FAILS+1))
else
    echo "ok   facts dump entry count ($EXPECTED_ENTRIES)"
fi

# --- model load checks ---
if [ "$WITH_MODEL" = "1" ]; then
    if [ -z "$HARNESS" ]; then
        echo "FAIL --with-model needs a harness path"
        FAILS=$((FAILS+1))
    else
        HARNESS_SRC="${HARNESS_SRC:-$REPO/tests/moe-bank/moe_bank_trace.cpp}"
        g++ -std=c++17 -O2 -Wall -Wextra -I"$REPO/include" -I"$REPO/ggml/include" \
            "$HARNESS_SRC" -o "$HARNESS" \
            "$BUILD_DIR/bin/libllama.so" "$BUILD_DIR/bin/libggml-base.so" \
            "$BUILD_DIR/bin/libggml-cpu.so" "$BUILD_DIR/bin/libggml.so" \
            -Wl,-rpath,"$BUILD_DIR/bin" >> "$LOG" 2>&1
        { echo "### harness build exit=$?"; ls -l --time-style=full-iso "$HARNESS_SRC" "$HARNESS"; echo; } >> "$LOG"
        # loader index must equal the facts-derived index entry for entry
        "$HARNESS" --model "$MODEL" --mode index --moe-experts-ondisk on \
            --dump-expert-index "$WORK/loader_index.txt" > "$WORK/index.out" 2>&1
        rc=$?
        { echo "### harness index exit=$rc"; cat "$WORK/index.out"; echo; } >> "$LOG"
        if [ "$rc" -ne 0 ]; then
            echo "FAIL harness index: exit $rc"; FAILS=$((FAILS+1))
        elif ! diff -u <(grep '^ENTRY ' "$WORK/facts_index.txt") <(grep '^ENTRY ' "$WORK/loader_index.txt") > "$WORK/index.diff"; then
            echo "FAIL loader index differs from facts index (see $WORK/index.diff)"
            FAILS=$((FAILS+1))
        else
            echo "ok   loader index equals facts index"
        fi

        if [ "$rc" -eq 0 ]; then
            # size_data must exclude the on-disk expert bytes, so load progress reaches 1.0
            if grep -Eq 'LOAD .*progress_full=1' "$WORK/index.out"; then
                echo "ok   load progress reached 1.0 (expert bytes excluded from size_data)"
            else
                echo "FAIL load progress: did not reach 1.0, size_data likely includes expert bytes"
                FAILS=$((FAILS+1))
            fi

            # expert pages must not be faulted in at load; a populated expert mapping shows up as peak RSS
            rss=$(sed -n 's/.*LOAD maxrss_kib=\([0-9][0-9]*\).*/\1/p' "$WORK/index.out" | head -1)
            RSS_LIMIT_KIB="${RSS_LIMIT_KIB:-2600000}"
            if [ -z "$rss" ]; then
                echo "FAIL load RSS: no maxrss_kib reported"
                FAILS=$((FAILS+1))
            elif [ "$rss" -gt "$RSS_LIMIT_KIB" ]; then
                echo "FAIL load RSS: ${rss} KiB > ${RSS_LIMIT_KIB} KiB, expert pages were populated"
                FAILS=$((FAILS+1))
            else
                echo "ok   load RSS ${rss} KiB <= ${RSS_LIMIT_KIB} KiB (expert pages not populated)"
            fi
        fi

        # flag on: decode must fail loudly, not produce logits
        "$HARNESS" --model "$MODEL" --prompts "${PROMPTS:-prompts}" --out "$WORK/on" \
            --mode logits --moe-experts-ondisk on --n-predict 1 > "$WORK/on.out" 2>&1
        rc=$?
        { echo "### harness flag-on decode exit=$rc"; cat "$WORK/on.out"; echo; } >> "$LOG"
        # the decode guard must raise its own error and return 1; a signal (e.g. SIGABRT, 134) must fail
        guard_msg="has no data: expert weights are on disk (moe_experts_ondisk) and expert streaming is not implemented"
        if [ "$rc" -eq 1 ] && grep -q "$guard_msg" "$WORK/on.out"; then
            if [ -s "$WORK/on.final.bin" ]; then
                echo "FAIL flag-on decode: wrote logits despite the guard"
                FAILS=$((FAILS+1))
            else
                echo "ok   flag-on decode exits 1 with the guard error and writes no logits"
            fi
        else
            echo "FAIL flag-on decode: expected exit 1 and the guard error (got exit $rc)"
            FAILS=$((FAILS+1))
        fi

        # flag off: two runs must be bit-identical
        "$HARNESS" --model "$MODEL" --prompts "${PROMPTS:-prompts}" --out "$WORK/off_a" \
            --mode logits --moe-experts-ondisk off --n-predict 1 > "$WORK/off_a.out" 2>&1
        rc_a=$?
        "$HARNESS" --model "$MODEL" --prompts "${PROMPTS:-prompts}" --out "$WORK/off_b" \
            --mode logits --moe-experts-ondisk off --n-predict 1 > "$WORK/off_b.out" 2>&1
        rc_b=$?
        { echo "### harness flag-off runs exit=$rc_a/$rc_b"; cat "$WORK/off_a.out"; cat "$WORK/off_b.out"; echo; } >> "$LOG"
        if [ "$rc_a" -eq 0 ] && [ "$rc_b" -eq 0 ] && cmp -s "$WORK/off_a.final.bin" "$WORK/off_b.final.bin"; then
            echo "ok   flag-off logits are bit-identical across runs"
        else
            echo "FAIL flag-off logits differ or the run failed"
            FAILS=$((FAILS+1))
        fi

        # cold-cache residency: btrfs ignores fadvise, so also reclaim the cgroup page cache when possible
        CG_DIR="/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup 2>/dev/null)"
        if [ -w "$CG_DIR/memory.reclaim" ]; then
            echo 8G > "$CG_DIR/memory.reclaim" 2>/dev/null || true
            echo "### residency cold: wrote $CG_DIR/memory.reclaim" >> "$LOG"
        fi
        "$HARNESS" --model "$MODEL" --mode residency --moe-experts-ondisk on \
            --residency "$WORK/residency.txt" > "$WORK/residency.out" 2>&1
        rc=$?
        { echo "### harness residency exit=$rc"; cat "$WORK/residency.out"; cat "$WORK/residency.txt"; echo; } >> "$LOG"
        if [ "$rc" -ne 0 ]; then
            echo "FAIL residency: exit $rc"; FAILS=$((FAILS+1))
        else
            echo "ok   residency report written ($WORK/residency.txt)"
            # pages fully inside expert entries must stay near zero; only shared-page readahead remains
            interior=$(awk -F'resident_pages=' '/^INTERIOR /{s+=$2} END{print s+0}' "$WORK/residency.txt" 2>/dev/null)
            INTERIOR_LIMIT="${INTERIOR_LIMIT:-4096}"
            if [ -z "$interior" ]; then
                echo "FAIL residency: no INTERIOR lines in report"
                FAILS=$((FAILS+1))
            elif [ "$interior" -gt "$INTERIOR_LIMIT" ]; then
                echo "FAIL residency: interior expert resident pages ${interior} > ${INTERIOR_LIMIT}, expert data was populated"
                FAILS=$((FAILS+1))
            else
                echo "ok   residency: interior expert resident pages ${interior} <= ${INTERIOR_LIMIT}"
            fi
        fi

        # flag on must reject GPU offload, tensor split and mlock before any expert bytes are used
        reject() { # name regex args...
            local name=$1 rx=$2; shift 2
            local out rc
            out=$("$HARNESS" --model "$MODEL" --mode index --moe-experts-ondisk on "$@" 2>&1); rc=$?
            { echo "### reject $name (args: $*) exit=$rc"; echo "$out"; echo; } >> "$LOG"
            if [ "$rc" -eq 0 ]; then
                echo "FAIL reject $name: exit 0, the guard did not fire"; FAILS=$((FAILS+1)); return
            fi
            if ! grep -Eq "$rx" <<<"$out"; then
                echo "FAIL reject $name: output lacks /$rx/"; FAILS=$((FAILS+1)); return
            fi
            echo "ok   reject $name"
        }
        reject ngl 'not supported with GPU offload'               --n-gpu-layers 1
        reject split 'not supported with LLAMA_SPLIT_MODE_TENSOR' --split-mode tensor
        reject mlock 'not supported with mlock'                   --mlock on
    fi
else
    echo "skip model checks (pass --with-model and a harness to run them)"
fi

if [ "$FAILS" -ne 0 ]; then
    echo "RESULT FAIL $FAILS"
    exit 1
fi
echo "RESULT PASS"
