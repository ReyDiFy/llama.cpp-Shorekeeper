#!/usr/bin/env bash
# Init-time refusals for the MoE bank:
#   - --override-tensor on an expert tensor while the flag is on
#   - deepseek4 hash-routed layers
#   - llama4 weights applied before the FFN
#   - Hadamard-folded experts
#   - LoRA adapters applied to a bank context
#
# Each refusal has a test build mutation that removes it. The mutation run must
# finish normally and produce the same logits as the reference run.
#
# An external LLAMA_MOE_BANK_TEST_MODE is merged into every run, so setting it
# to one allow-* mutation makes the matching refusal check fail on purpose.
#
# Required environment:
#   QUANTIZE_BIN    llama-quantize of the normal build
#   WORK_DIR        output directory on a filesystem that supports O_DIRECT
# Optional:
#   TRACE_BIN       moe_bank_trace against the normal build
#                   (default: $BUILD_DIR/bin/moe_bank_trace)
#   TRACE_TEST_BIN  moe_bank_trace against the LLAMA_MOE_BANK_TESTING build
#                   (default: $TEST_BUILD_DIR/bin/moe_bank_trace)
#   BUILD_DIR       normal build (default: $REPO_DIR/build-release)
#   TEST_BUILD_DIR  test build (default: $REPO_DIR/build-banktest)
#   PYTHON          python with gguf-py importable (default: python3)
#   REPO_DIR        llama.cpp checkout (default: two levels above this script)
#
# The trace harness must support --override-tensor and --check-lora.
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
TEST_BUILD_DIR="${TEST_BUILD_DIR:-$REPO_DIR/build-banktest}"
TRACE_BIN="${TRACE_BIN:-$BUILD_DIR/bin/moe_bank_trace}"
TRACE_TEST_BIN="${TRACE_TEST_BIN:-$TEST_BUILD_DIR/bin/moe_bank_trace}"
[ -x "$TRACE_BIN" ] || { echo "TRACE_BIN is not executable: $TRACE_BIN (build the moe_bank_trace target)"; exit 2; }
[ -x "$TRACE_TEST_BIN" ] || { echo "TRACE_TEST_BIN is not executable: $TRACE_TEST_BIN (build the moe_bank_trace target)"; exit 2; }
: "${QUANTIZE_BIN:?set QUANTIZE_BIN to llama-quantize}"
: "${WORK_DIR:?set WORK_DIR to a directory on a filesystem with O_DIRECT}"
PYTHON="${PYTHON:-python3}"

EXTRA_MODE="${LLAMA_MOE_BANK_TEST_MODE:-}"
mode() { # mode [internal-mode]
    local m="${1:-}"
    if [ -n "$EXTRA_MODE" ]; then
        m="${m:+$m,}$EXTRA_MODE"
    fi
    printf '%s' "$m"
}

mkdir -p "$WORK_DIR/prompts"
printf 'test\tp0\tp0.txt\n' > "$WORK_DIR/prompts/manifest.tsv"
printf 'abc' > "$WORK_DIR/prompts/p0.txt"
cd "$WORK_DIR" || exit 1

FAIL=0
pass() { echo "ok   $*"; }
fail() { echo "FAIL $*"; FAIL=$((FAIL+1)); }

if [ ! -s merged-q4.gguf ]; then
    "$PYTHON" "$REPO_DIR/tests/moe-bank/make_layout_model.py" merged-f32.gguf granite_swa || exit 1
    "$QUANTIZE_BIN" --pure merged-f32.gguf merged-q4.gguf Q4_K 4 > quantize.log 2>&1 || {
        echo "FAIL merged: quantize"; exit 1; }
fi

run() { # name out-prefix command...
    local name=$1; shift
    local out=$1; shift
    "$@" > "$out.log" 2>&1
    echo "$?" > "$out.exit"
}

ARGS=(--model merged-q4.gguf --prompts "$WORK_DIR/prompts" --mode logits --hook off
      --limit 1 --n-predict 8 --max-prompt-tokens 16 --n-ctx 128 --repack off
      --threads 2 --moe-experts-ondisk on --moe-bank-slots 8)
OVERRIDE='blk\.[0-9]+\.ffn_.*_exps\.weight'

run ref "$WORK_DIR/ref" "$TRACE_BIN" "${ARGS[@]}" --out "$WORK_DIR/ref"
BASE="$WORK_DIR/ref.final.bin"
if [ "$(cat "$WORK_DIR/ref.exit")" != 0 ] || [ ! -s "$BASE" ]; then
    echo "FAIL ref: exit=$(cat "$WORK_DIR/ref.exit")"; exit 1
fi

check_error() { # name out-prefix regex
    local name=$1 out=$2 rx=$3
    local rc; rc=$(cat "$out.exit")
    if [ "$rc" != 0 ] && grep -q "$rx" "$out.log"; then
        pass "$name: exit=$rc, expected message present"
    else
        fail "$name: exit=$rc, message missing"
    fi
}

check_same() { # name out-prefix
    local name=$1 out=$2
    if [ "$(cat "$out.exit")" != 0 ]; then
        fail "$name: run exit=$(cat "$out.exit")"
    elif cmp -s "$BASE" "$out.final.bin"; then
        pass "$name: refused check removed, logits match"
    else
        fail "$name: logits differ"
    fi
}

# --override-tensor that matches an expert tensor is refused at load
run override "$WORK_DIR/override" \
    env LLAMA_MOE_BANK_TEST_MODE="$(mode)" "$TRACE_TEST_BIN" "${ARGS[@]}" \
    --override-tensor "$OVERRIDE" --out "$WORK_DIR/override"
check_error override "$WORK_DIR/override" "matches --override-tensor"

run override-allow "$WORK_DIR/override-allow" \
    env LLAMA_MOE_BANK_TEST_MODE="$(mode allow-expert-override)" "$TRACE_TEST_BIN" "${ARGS[@]}" \
    --override-tensor "$OVERRIDE" --out "$WORK_DIR/override-allow"
check_same override-allow "$WORK_DIR/override-allow"

# deepseek4 hash-routed layers
run a12 "$WORK_DIR/a12" env LLAMA_MOE_BANK_TEST_MODE="$(mode pretend-a12)" "$TRACE_TEST_BIN" \
    "${ARGS[@]}" --out "$WORK_DIR/a12"
check_error a12 "$WORK_DIR/a12" "deepseek4 hash-routed layers"

run a12-allow "$WORK_DIR/a12-allow" \
    env LLAMA_MOE_BANK_TEST_MODE="$(mode pretend-a12,allow-a12)" "$TRACE_TEST_BIN" \
    "${ARGS[@]}" --out "$WORK_DIR/a12-allow"
check_same a12-allow "$WORK_DIR/a12-allow"

# llama4 weights applied before the FFN
run llama4 "$WORK_DIR/llama4" env LLAMA_MOE_BANK_TEST_MODE="$(mode pretend-a14-llama4)" "$TRACE_TEST_BIN" \
    "${ARGS[@]}" --out "$WORK_DIR/llama4"
check_error llama4 "$WORK_DIR/llama4" "llama4 weights applied before the FFN"

run llama4-allow "$WORK_DIR/llama4-allow" \
    env LLAMA_MOE_BANK_TEST_MODE="$(mode pretend-a14-llama4,allow-a14-llama4)" "$TRACE_TEST_BIN" \
    "${ARGS[@]}" --out "$WORK_DIR/llama4-allow"
check_same llama4-allow "$WORK_DIR/llama4-allow"

# Hadamard-folded experts
run hdmd "$WORK_DIR/hdmd" env LLAMA_MOE_BANK_TEST_MODE="$(mode pretend-a14-hdmd)" "$TRACE_TEST_BIN" \
    "${ARGS[@]}" --out "$WORK_DIR/hdmd"
check_error hdmd "$WORK_DIR/hdmd" "Hadamard-folded experts"

run hdmd-allow "$WORK_DIR/hdmd-allow" \
    env LLAMA_MOE_BANK_TEST_MODE="$(mode pretend-a14-hdmd,allow-a14-hdmd)" "$TRACE_TEST_BIN" \
    "${ARGS[@]}" --out "$WORK_DIR/hdmd-allow"
check_same hdmd-allow "$WORK_DIR/hdmd-allow"

# LoRA applied after context init
run lora "$WORK_DIR/lora" env LLAMA_MOE_BANK_TEST_MODE="$(mode)" \
    "$TRACE_TEST_BIN" "${ARGS[@]}" --check-lora --out "$WORK_DIR/lora"
if [ "$(cat "$WORK_DIR/lora.exit")" = 0 ] &&
        grep -q "LORA_REFUSAL rc=-1" "$WORK_DIR/lora.log" &&
        grep -q "does not support LoRA adapters" "$WORK_DIR/lora.log"; then
    pass "lora: applied adapter refused with its own message"
else
    fail "lora: exit=$(cat "$WORK_DIR/lora.exit"), refusal missing"
fi

run lora-allow "$WORK_DIR/lora-allow" \
    env LLAMA_MOE_BANK_TEST_MODE="$(mode allow-a14-lora)" "$TRACE_TEST_BIN" \
    "${ARGS[@]}" --check-lora --out "$WORK_DIR/lora-allow"
if [ "$(cat "$WORK_DIR/lora-allow.exit")" = 0 ] &&
        grep -q "LORA_REFUSAL rc=0" "$WORK_DIR/lora-allow.log"; then
    pass "lora-allow: refused check removed"
else
    fail "lora-allow: exit=$(cat "$WORK_DIR/lora-allow.exit"), refusal still present"
fi

echo "init failures=$FAIL"
[ "$FAIL" -eq 0 ]
