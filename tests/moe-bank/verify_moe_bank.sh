#!/usr/bin/env bash
# Mutation checks for the MoE bank (Phase 07 Stage 1).
#
# The logits checks need a llama.cpp build with -DLLAMA_MOE_BANK_TESTING=ON and
# an olmoe_trace binary linked against it. A normal build fails those checks
# because the injection points are compiled out.
#
# Required environment:
#   MODEL_GGUF      path to a q4_K/q6_K MoE GGUF that works with olmoe_trace
#   PROMPTS_DIR     prompt directory for olmoe_trace
# Optional:
#   TRACE_BIN       olmoe_trace against the normal build
#                   (default: $BUILD_DIR/bin/olmoe_trace)
#   TRACE_TEST_BIN  olmoe_trace against the LLAMA_MOE_BANK_TESTING build
#                   (default: $TEST_BUILD_DIR/bin/olmoe_trace)
#   BUILD_DIR       normal build (default: $REPO_DIR/build-release)
#   TEST_BUILD_DIR  test build (default: $REPO_DIR/build-banktest)
#   REPO_DIR        llama.cpp checkout (default: two levels above this script)
#   WORK_DIR        output directory (default: $TMPDIR/moe-bank.$$)
#   SLOTS           bank slots per layer (default: 8)
#
# Exit 0 only if every injected fault is detected.
set -u

REPO_DIR="${REPO_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}"
BUILD_DIR="${BUILD_DIR:-$REPO_DIR/build-release}"
TEST_BUILD_DIR="${TEST_BUILD_DIR:-$REPO_DIR/build-banktest}"
: "${MODEL_GGUF:?set MODEL_GGUF to a MoE GGUF}"
: "${PROMPTS_DIR:?set PROMPTS_DIR to the prompt directory}"
TRACE_BIN="${TRACE_BIN:-$BUILD_DIR/bin/olmoe_trace}"
TRACE_TEST_BIN="${TRACE_TEST_BIN:-$TEST_BUILD_DIR/bin/olmoe_trace}"
[ -x "$TRACE_BIN" ] || { echo "TRACE_BIN is not executable: $TRACE_BIN (build the olmoe_trace target)"; exit 2; }
[ -x "$TRACE_TEST_BIN" ] || { echo "TRACE_TEST_BIN is not executable: $TRACE_TEST_BIN (build the olmoe_trace target)"; exit 2; }
SLOTS="${SLOTS:-8}"
T="${WORK_DIR:-${TMPDIR:-/tmp}/moe-bank.$$}"
mkdir -p "$T"
FAIL=0

run() { # name out-prefix command...
    local name=$1; shift
    local out=$1; shift
    "$@" > "$out.log" 2>&1
    echo "$?" > "$out.exit"
}

ARGS=(--model "$MODEL_GGUF" --prompts "$PROMPTS_DIR" --mode logits --hook off --limit 1
      --n-predict 8 --threads 4 --max-prompt-tokens 96 --n-ctx 256 --any-dims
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
run s-min "$T/s-min" "$TRACE_BIN" --model "$MODEL_GGUF" --prompts "$PROMPTS_DIR" --mode logits --hook off \
    --limit 1 --n-predict 1 --threads 4 --max-prompt-tokens 96 --n-ctx 256 --any-dims \
    --moe-experts-ondisk on --moe-bank-slots 1 --repack off --out "$T/s-min"
check_error S-min "$T/s-min" "at least n_expert_used"

echo "mutation failures=$FAIL"
[ "$FAIL" -eq 0 ]
