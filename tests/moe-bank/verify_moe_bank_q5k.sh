#!/usr/bin/env bash
# Q5_K expert checks for the MoE bank.
#
# Builds the merged-layout fixture from the layout checks, quantizes it with
# Q5_K (so the expert tensors are Q5_K), splits it into three shards, and checks
# that the bank accepts the file and that flag-on logits match flag-off logits
# bit for bit across all shards. Q5_K experts used to be refused at init with
# "does not support q5_K experts", so this is the regression check for the
# accepted-type table.
#
# Required environment:
#   QUANTIZE_BIN    llama-quantize of the normal build
#   WORK_DIR        output directory on a filesystem that supports O_DIRECT
#                   (/tmp is usually tmpfs and fails at bank open)
# Optional:
#   TRACE_BIN       moe_bank_trace against the normal build
#                   (default: $BUILD_DIR/bin/moe_bank_trace)
#   SPLIT_BIN       llama-gguf-split of the normal build
#                   (default: $BUILD_DIR/bin/llama-gguf-split)
#   BUILD_DIR       normal build (default: $REPO_DIR/build-release)
#   PYTHON          python with gguf-py importable (default: python3)
#   REPO_DIR        llama.cpp checkout (default: two levels above this script)
#
# Exit 0 only if every check passes.
set -u

TIER=fast
while [ $# -gt 0 ]; do
    case "$1" in
        --tier)   TIER="${2:?--tier needs a value}"; shift 2 ;;
        --tier=*) TIER="${1#*=}"; shift ;;
        *) break ;;
    esac
done
if [ "$TIER" != "fast" ]; then
    echo "$(basename "$0") is a fast-tier script (got $TIER); run verify_moe_bank_slow.sh --tier slow" >&2
    exit 2
fi

REPO_DIR="${REPO_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}"
BUILD_DIR="${BUILD_DIR:-$REPO_DIR/build-release}"
TRACE_BIN="${TRACE_BIN:-$BUILD_DIR/bin/moe_bank_trace}"
SPLIT_BIN="${SPLIT_BIN:-$BUILD_DIR/bin/llama-gguf-split}"
[ -x "$TRACE_BIN" ] || { echo "TRACE_BIN is not executable: $TRACE_BIN (build the moe_bank_trace target)"; exit 2; }
[ -x "$SPLIT_BIN" ] || { echo "SPLIT_BIN is not executable: $SPLIT_BIN (build the llama-gguf-split target)"; exit 2; }
: "${QUANTIZE_BIN:?set QUANTIZE_BIN to llama-quantize}"
: "${WORK_DIR:?set WORK_DIR to a directory on a filesystem with O_DIRECT}"
PYTHON="${PYTHON:-python3}"

mkdir -p "$WORK_DIR/prompts"
printf 'test\tp0\tp0.txt\n' > "$WORK_DIR/prompts/manifest.tsv"
printf 'abc' > "$WORK_DIR/prompts/p0.txt"
cd "$WORK_DIR" || exit 1

FAIL=0
pass() { echo "ok   $*"; }
fail() { echo "FAIL $*"; FAIL=$((FAIL+1)); }

run() { # name command...
    local name=$1; shift
    "$@" > "$name.log" 2>&1
    echo "$?" > "$name.exit"
}

# the fixture has 43 tensors, 19 per shard puts expert tensors in three files
"$PYTHON" "$REPO_DIR/tests/moe-bank/make_layout_model.py" q5k-f32.gguf granite_swa || exit 1
"$QUANTIZE_BIN" --pure q5k-f32.gguf q5k.gguf Q5_K 4 > q5k-quantize.log 2>&1 || {
    echo "FAIL quantize"; exit 1; }
"$SPLIT_BIN" --split-max-tensors 19 q5k.gguf q5k-split > q5k-split.log 2>&1 || {
    echo "FAIL split"; exit 1; }

shard1=$(ls q5k-split-00001-of-*.gguf 2>/dev/null | head -1)
[ -n "$shard1" ] || { echo "FAIL split: no first shard"; exit 1; }

COMMON=(--prompts "$WORK_DIR/prompts" --mode logits --hook off --limit 1
        --n-predict 8 --max-prompt-tokens 16 --n-ctx 128 --repack off)

ref="ref-q5k"
run "$ref" "$TRACE_BIN" --model "$shard1" --threads 2 \
    --moe-experts-ondisk off --moe-bank-slots 0 --out "$ref" "${COMMON[@]}"
if [ "$(cat "$ref.exit")" != 0 ] || [ ! -s "$ref.final.bin" ]; then
    echo "FAIL reference run exit=$(cat "$ref.exit")"; exit 1
fi

# the fixture must spread the experts over several shards, otherwise the bank
# runs below would only read one file
idx="idx-q5k"
run "$idx" "$TRACE_BIN" --model "$shard1" --mode index --out "$idx" \
    --moe-experts-ondisk on --moe-bank-slots 8 --dump-expert-index "$idx.txt"
if [ "$(cat "$idx.exit")" != 0 ]; then
    fail "index: exit=$(cat "$idx.exit")"
    grep -m1 "does not support" "$idx.log" || true
else
    n_shard=$(awk '$1=="SHARD"{n++} END{print n+0}' "$idx.txt")
    used=$(awk '$1=="ENTRY"{print $5}' "$idx.txt" | sort -u | wc -l)
    if [ "$n_shard" -ge 2 ] && [ "$used" -ge 2 ]; then
        pass "index: Q5_K expert entries span $used of $n_shard shards"
    else
        fail "index: entries in $used of $n_shard shards"
    fi
fi

for s in 2 8; do
    on="bank-q5k-s$s"
    run "$on" "$TRACE_BIN" --model "$shard1" --threads 2 \
        --moe-experts-ondisk on --moe-bank-slots "$s" --out "$on" "${COMMON[@]}"
    if [ "$(cat "$on.exit")" != 0 ]; then
        fail "slots=$s: bank run exit=$(cat "$on.exit")"
        grep -m1 "does not support" "$on.log" || true
    elif cmp -s "$ref.final.bin" "$on.final.bin"; then
        pass "slots=$s: logits match flag-off across shards"
    else
        fail "slots=$s: logits differ from flag-off"
    fi
done

# Q5_K slots are 5.5 bits per weight: down 45056 B + gate_up 90112 B per expert,
# 8 slots, 4 layers -> 4.13 MiB bank
log="bank-q5k-s8.log"
if grep -q "8 slots per layer, 4 of 4 layers, 4.13 MiB bank" "$log"; then
    pass "Q5_K block sizes in the bank slots"
else
    fail "expected the Q5_K S=8 bank line in $log"
fi

echo "q5k failures=$FAIL"
[ "$FAIL" -eq 0 ]
