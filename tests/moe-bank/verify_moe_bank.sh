#!/usr/bin/env bash
# Mutation checks for the MoE bank, fast tier.
#
# Uses a synthetic 4-layer/8-expert/top-2 gate-less fixture, so no real model is
# needed. The logits checks need a llama.cpp build with
# -DLLAMA_MOE_BANK_TESTING=ON and a moe_bank_trace binary linked against it. A
# normal build fails those checks because the injection points are compiled out.
#
# Required environment:
#   QUANTIZE_BIN    llama-quantize of the normal build
#   WORK_DIR        output directory on a filesystem that supports O_DIRECT
#                   (/tmp is usually tmpfs and fails at bank open)
# Optional:
#   TRACE_BIN       moe_bank_trace against the normal build
#                   (default: $BUILD_DIR/bin/moe_bank_trace)
#   TRACE_TEST_BIN  moe_bank_trace against the LLAMA_MOE_BANK_TESTING build
#                   (default: $TEST_BUILD_DIR/bin/moe_bank_trace)
#   BUILD_DIR       normal build (default: $REPO_DIR/build-release)
#   TEST_BUILD_DIR  test build (default: $REPO_DIR/build-banktest)
#   PYTHON          python with gguf-py importable (default: python3)
#   REPO_DIR        llama.cpp checkout (default: two levels above this script)
#   SLOTS           bank slots per layer (default: 4, the fixture has 8 experts)
#
# Exit 0 only if every injected fault is detected.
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
TEST_BUILD_DIR="${TEST_BUILD_DIR:-$REPO_DIR/build-banktest}"
: "${QUANTIZE_BIN:?set QUANTIZE_BIN to llama-quantize}"
: "${WORK_DIR:?set WORK_DIR to a directory on a filesystem with O_DIRECT}"
PYTHON="${PYTHON:-python3}"
TRACE_BIN="${TRACE_BIN:-$BUILD_DIR/bin/moe_bank_trace}"
TRACE_TEST_BIN="${TRACE_TEST_BIN:-$TEST_BUILD_DIR/bin/moe_bank_trace}"
[ -x "$TRACE_BIN" ] || { echo "TRACE_BIN is not executable: $TRACE_BIN (build the moe_bank_trace target)"; exit 2; }
[ -x "$TRACE_TEST_BIN" ] || { echo "TRACE_TEST_BIN is not executable: $TRACE_TEST_BIN (build the moe_bank_trace target)"; exit 2; }
SLOTS="${SLOTS:-4}"

T="$WORK_DIR/mutations"
mkdir -p "$T/prompts"
printf 'test\tp0\tp0.txt\n' > "$T/prompts/manifest.tsv"
printf 'abc' > "$T/prompts/p0.txt"
cd "$T" || exit 1
FAIL=0

if [ ! -s fixture-q4.gguf ]; then
    "$PYTHON" "$REPO_DIR/tests/moe-bank/make_layout_model.py" fixture-f32.gguf ernie4_5-moe || exit 1
    "$QUANTIZE_BIN" --pure fixture-f32.gguf fixture-q4.gguf Q4_K 4 > fixture-quantize.log 2>&1 || {
        echo "FAIL fixture: quantize"; exit 1; }
    rm -f fixture-f32.gguf
fi

run() { # name out-prefix command...
    local name=$1; shift
    local out=$1; shift
    "$@" > "$out.log" 2>&1
    echo "$?" > "$out.exit"
}

ARGS=(--model fixture-q4.gguf --prompts "$T/prompts" --mode logits --hook off --limit 1
      --n-predict 8 --threads 2 --max-prompt-tokens 16 --n-ctx 128
      --moe-experts-ondisk on --moe-bank-slots "$SLOTS" --repack off)

# reference run from the normal build
run clean "$T/clean" "$TRACE_BIN" "${ARGS[@]}" --out "$T/clean"
BASE=$T/clean.final.bin
if [ "$(cat "$T/clean.exit")" != 0 ] || [ ! -s "$BASE" ]; then
    echo "FAIL clean: exit=$(cat "$T/clean.exit")"; exit 1
fi

check_diff() { # name out-prefix
    local name=$1 out=$2
    if [ "$(cat "$out.exit")" != 0 ]; then
        echo "FAIL $name: run exit=$(cat "$out.exit")"; FAIL=$((FAIL+1)); return
    fi
    if cmp -s "$BASE" "$out.final.bin"; then
        echo "FAIL $name: logits unchanged"; FAIL=$((FAIL+1))
    else
        echo "ok   $name: logits differ"
    fi
}

check_error() { # name out-prefix regex
    local name=$1 out=$2 rx=$3
    local rc; rc=$(cat "$out.exit")
    if [ "$rc" != 0 ] && grep -q "$rx" "$out.log"; then
        echo "ok   $name: exit=$rc, expected message present"
    else
        echo "FAIL $name: exit=$rc, message missing"; FAIL=$((FAIL+1))
    fi
}

run skip-fill "$T/skip-fill" env LLAMA_MOE_BANK_TEST_MODE=skip-fill "$TRACE_TEST_BIN" "${ARGS[@]}" --out "$T/skip-fill"
check_diff skip-fill "$T/skip-fill"

run skip-slot "$T/skip-slot" env LLAMA_MOE_BANK_TEST_MODE=skip-slot-update "$TRACE_TEST_BIN" "${ARGS[@]}" --out "$T/skip-slot"
check_diff skip-slot-update "$T/skip-slot"

run no-inval "$T/no-inval" env LLAMA_MOE_BANK_TEST_MODE=no-invalidate "$TRACE_TEST_BIN" "${ARGS[@]}" --out "$T/no-inval"
check_diff no-invalidate "$T/no-inval"

run corrupt "$T/corrupt" env LLAMA_MOE_BANK_TEST_MODE=corrupt-byte "$TRACE_TEST_BIN" "${ARGS[@]}" --out "$T/corrupt"
check_diff corrupt-byte "$T/corrupt"

run evict-cur "$T/evict-cur" env LLAMA_MOE_BANK_TEST_MODE=evict-current "$TRACE_TEST_BIN" "${ARGS[@]}" --out "$T/evict-cur"
check_error evict-current "$T/evict-cur" "test would evict an expert of the current ubatch"

run eio "$T/eio" env LLAMA_MOE_BANK_TEST_MODE=eio "$TRACE_TEST_BIN" "${ARGS[@]}" --out "$T/eio"
check_error eio "$T/eio" "injected EIO"

run shrink "$T/shrink" env LLAMA_MOE_BANK_TEST_MODE=shrink-scratch "$TRACE_TEST_BIN" "${ARGS[@]}" --out "$T/shrink"
check_error shrink-scratch "$T/shrink" "needs more than 4 distinct experts"

# fewer slots than n_expert_used is refused at context init, before any decode
run s-min "$T/s-min" "$TRACE_BIN" --model fixture-q4.gguf --prompts "$T/prompts" --mode logits --hook off \
    --limit 1 --n-predict 1 --threads 2 --max-prompt-tokens 16 --n-ctx 128 \
    --moe-experts-ondisk on --moe-bank-slots 1 --repack off --out "$T/s-min"
check_error S-min "$T/s-min" "at least n_expert_used"

# explicit slots win over the budget field: a 1 MiB budget would refuse on its own
run both "$T/both" "$TRACE_BIN" "${ARGS[@]}" --moe-bank-budget-mib 1 --out "$T/both"
if [ "$(cat "$T/both.exit")" != 0 ]; then
    echo "FAIL slots-over-budget: exit=$(cat "$T/both.exit")"; FAIL=$((FAIL+1))
elif ! grep -q "budget is ignored" "$T/both.log"; then
    echo "FAIL slots-over-budget: the run did not report that slots win"; FAIL=$((FAIL+1))
elif ! cmp -s "$BASE" "$T/both.final.bin"; then
    echo "FAIL slots-over-budget: logits differ from the explicit-slot run"; FAIL=$((FAIL+1))
else
    echo "ok   slots-over-budget: slots win and the logits are unchanged"
fi

echo "mutation failures=$FAIL"
[ "$FAIL" -eq 0 ]
