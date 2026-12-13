#!/usr/bin/env bash
# Slow tier: real gpt-oss-20b MXFP4 oracle, cached flag-off logits, timing,
# Phase 06 expert index and sanitizer runs.
#
# The flag-off logits of t01, t02 and t03 are cached under $REFS_DIR, keyed by
# the model SHA-256, the prompt id, the prompt file SHA-256, the token counts
# and the repack setting. A missing reference is computed once and reused byte
# for byte. Timings are always measured and never cached.
#
# Required environment:
#   GPTOSS_MODEL    gpt-oss-20b-MXFP4.gguf
#   PROMPTS_DIR     prompt manifest directory with t01, t02, t03
# Optional:
#   TRACE_BIN       moe_bank_trace against the normal build
#                   (default: $BUILD_DIR/bin/moe_bank_trace)
#   TRACE_TEST_BIN  moe_bank_trace against the LLAMA_MOE_BANK_TESTING build
#                   (default: $TEST_BUILD_DIR/bin/moe_bank_trace)
#   SANITIZER_TRACE_BIN  moe_bank_trace against an ASan/UBSan build
#   EXPERT_INDEX_BIN     test-moe-expert-index of the normal build
#                        (default: $BUILD_DIR/bin/test-moe-expert-index)
#   GPTOSS_FACTS         facts json used by the Phase 06 checks
#                        (default: ~/moe-ssd-bench/facts/model_facts_gptoss_mxfp4.json)
#   REFS_DIR        reference cache (default: ~/moe-ssd-bench/refs)
#   BUILD_DIR       normal build (default: $REPO_DIR/build-release)
#   TEST_BUILD_DIR  test build (default: $REPO_DIR/build-banktest)
#   REPO_DIR        llama.cpp checkout (default: two levels above this script)
#   WORK_DIR        output directory on a filesystem that supports O_DIRECT
#   SLOTS           bank slots per layer (default: 4)
#   PROMPT_IDS      prompts to check (default: "t01 t02 t03")
#
# --sanitizer runs the oracle against SANITIZER_TRACE_BIN and skips the timings
# and the Phase 06 checks.
# Exit 0 only if every check passes.
set -u

TIER=slow
SANITIZER=0
while [ $# -gt 0 ]; do
    case "$1" in
        --tier)      TIER="${2:?--tier needs a value}"; shift 2 ;;
        --tier=*)    TIER="${1#*=}"; shift ;;
        --sanitizer) SANITIZER=1; shift ;;
        *) break ;;
    esac
done
if [ "$TIER" != "slow" ]; then
    echo "$(basename "$0") is the slow-tier script (got $TIER); the fast scripts take --tier fast" >&2
    exit 2
fi

REPO_DIR="${REPO_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}"
BUILD_DIR="${BUILD_DIR:-$REPO_DIR/build-release}"
TEST_BUILD_DIR="${TEST_BUILD_DIR:-$REPO_DIR/build-banktest}"
: "${GPTOSS_MODEL:?set GPTOSS_MODEL to gpt-oss-20b-MXFP4.gguf}"
: "${PROMPTS_DIR:?set PROMPTS_DIR to the prompt manifest directory}"
REFS_DIR="${REFS_DIR:-$HOME/moe-ssd-bench/refs}"
TRACE_BIN="${TRACE_BIN:-$BUILD_DIR/bin/moe_bank_trace}"
TRACE_TEST_BIN="${TRACE_TEST_BIN:-$TEST_BUILD_DIR/bin/moe_bank_trace}"
if [ "$SANITIZER" = "1" ]; then
    TRACE_BIN="${SANITIZER_TRACE_BIN:?set SANITIZER_TRACE_BIN to the sanitizer build of moe_bank_trace}"
fi
[ -x "$TRACE_BIN" ] || { echo "TRACE_BIN is not executable: $TRACE_BIN (build the moe_bank_trace target)"; exit 2; }
if [ "$SANITIZER" != "1" ]; then
    [ -x "$TRACE_TEST_BIN" ] || { echo "TRACE_TEST_BIN is not executable: $TRACE_TEST_BIN (build the moe_bank_trace target)"; exit 2; }
fi
SLOTS="${SLOTS:-4}"
PROMPT_IDS="${PROMPT_IDS:-t01 t02 t03}"

export GPTOSS_MODEL TRACE_BIN PROMPTS_DIR REFS_DIR
# shellcheck source=ref_cache.sh
. "$REPO_DIR/tests/moe-bank/ref_cache.sh"

W="${WORK_DIR:-${TMPDIR:-/tmp/opencode}/moe-bank-slow.$$}"
mkdir -p "$W" || exit 1
FAIL=0
pass() { echo "ok   $*"; }
fail() { echo "FAIL $*"; FAIL=$((FAIL+1)); }

COMMON=(--model "$GPTOSS_MODEL" --prompts "$PROMPTS_DIR" --mode logits --hook off
        --limit 1 --n-predict 16 --threads 4 --max-prompt-tokens 96 --n-ctx 256 --repack off)

for id in $PROMPT_IDS; do
    if ! ref_ensure "$id" 96 16 off "$W/$id"; then
        fail "$id: reference logits unavailable"; continue
    fi
    "$TRACE_BIN" "${COMMON[@]}" --prompt-id "$id" --moe-experts-ondisk on \
        --moe-bank-slots "$SLOTS" --moe-bank-budget-mib 0 --out "$W/$id.on" > "$W/$id.on.log" 2>&1
    rc=$?
    if [ "$rc" -ne 0 ] || [ ! -s "$W/$id.on.final.bin" ]; then
        fail "$id: bank run exit=$rc"
    elif cmp -s "$W/$id.final.bin" "$W/$id.on.final.bin"; then
        pass "$id: bank logits equal the cached flag-off reference"
    else
        fail "$id: bank logits differ from the cached flag-off reference"
    fi
done

# timing: both baselines are measurements and are never cached
if [ "$SANITIZER" != "1" ]; then
    BENCH=(--model "$GPTOSS_MODEL" --prompts "$PROMPTS_DIR" --mode bench
           --limit 1 --n-predict 16 --threads 4 --max-prompt-tokens 96 --n-ctx 256 --repack off --runs 3)
    for hook in off on; do
        "$TRACE_BIN" "${BENCH[@]}" --hook "$hook" --moe-experts-ondisk "$([ "$hook" = on ] && echo on || echo off)" \
            --moe-bank-slots "$([ "$hook" = on ] && echo "$SLOTS" || echo 0)" --out "$W/bench-$hook" \
            > "$W/bench-$hook.log" 2>&1
        rc=$?
        if [ "$rc" -ne 0 ]; then
            fail "timing hook=$hook: exit=$rc"
        else
            pass "timing hook=$hook: $(grep -o 'BENCH SUMMARY.*' "$W/bench-$hook.log" | tail -1)"
        fi
    done
fi

# budget: the field picks the largest slots that fit after the safety margin,
# and refuses a cap that cannot hold the minimum
budget_case() { # name budget expect slots
    local name=$1 budget=$2 expect=$3 slots=$4
    "$TRACE_BIN" "${COMMON[@]}" --prompt-id t01 --moe-experts-ondisk on \
        --moe-bank-slots 0 --moe-bank-budget-mib "$budget" --out "$W/$name" > "$W/$name.log" 2>&1
    local rc=$?
    if [ "$expect" = refuse ]; then
        if [ "$rc" -ne 0 ] && grep -q "budget cannot hold the minimum" "$W/$name.log" && \
                grep -q "safety margin" "$W/$name.log"; then
            pass "$name: ${budget} MiB is refused and the message shows the margin"
        else
            fail "$name: ${budget} MiB should be refused with the margin (exit=$rc)"
        fi
    elif [ "$rc" -ne 0 ]; then
        fail "$name: ${budget} MiB failed with exit=$rc"
    elif grep -q "selects $slots slots per layer" "$W/$name.log"; then
        pass "$name: ${budget} MiB selects $slots slots per layer"
    else
        fail "$name: ${budget} MiB did not select $slots slots per layer"
    fi
}

accept_case() { # name slots
    local name=$1 slots=$2
    "$TRACE_BIN" "${COMMON[@]}" --prompt-id t01 --moe-experts-ondisk on \
        --moe-bank-slots "$slots" --moe-bank-budget-mib 0 --out "$W/$name" > "$W/$name.log" 2>&1
    if [ "$?" -eq 0 ]; then
        pass "$name: $slots slots per layer is accepted"
    else
        fail "$name: $slots slots per layer was not accepted"
    fi
}

# 4096 MiB with S=4 and 5120 MiB with S=8 must accept
accept_case slots-4 4
accept_case slots-8 8
budget_case budget-4096 4096 accept 4
budget_case budget-5120 5120 accept 7
budget_case budget-5376 5376 accept 8
budget_case budget-3584 3584 refuse 0

# phase 06: expert index and metadata-only expert loading on the real model
if [ "$SANITIZER" != "1" ]; then
    EXPERT_INDEX_BIN="${EXPERT_INDEX_BIN:-$BUILD_DIR/bin/test-moe-expert-index}"
    FACTS="${GPTOSS_FACTS:-$HOME/moe-ssd-bench/facts/model_facts_gptoss_mxfp4.json}"
    if [ ! -x "$EXPERT_INDEX_BIN" ]; then
        fail "phase 06: test binary not found: $EXPERT_INDEX_BIN"
    elif [ ! -s "$FACTS" ]; then
        fail "phase 06: facts not found: $FACTS"
    else
        LOG="$W/phase06.log" PROMPTS="$PROMPTS_DIR" BUILD_DIR="$BUILD_DIR" \
            bash "$REPO_DIR/tests/verify-moe-expert-index.sh" \
                "$EXPERT_INDEX_BIN" "$GPTOSS_MODEL" "$FACTS" "$W/moe_bank_trace" --with-model
        if [ "$?" -eq 0 ]; then
            pass "phase 06: expert index matches the facts and the load checks pass"
        else
            fail "phase 06: see $W/phase06.log"
        fi
    fi
fi

if [ "$SANITIZER" != "1" ]; then
    # the preflight mutation must remove the refusal at 3584 MiB
    env LLAMA_MOE_BANK_TEST_MODE=no-preflight "$TRACE_TEST_BIN" "${COMMON[@]}" --prompt-id t01 \
        --moe-experts-ondisk on --moe-bank-slots 0 --moe-bank-budget-mib 3584 \
        --out "$W/no-preflight" > "$W/no-preflight.log" 2>&1
    rc=$?
    if [ "$rc" -eq 0 ] && ! grep -q "budget cannot hold the minimum" "$W/no-preflight.log"; then
        pass "no-preflight: the 3584 MiB refusal is gone"
    else
        fail "no-preflight: expected the mutated run to pass (exit=$rc)"
    fi
fi

echo "slow tier failures=$FAIL"
[ "$FAIL" -eq 0 ]
