#!/usr/bin/env bash
# Staging size checks for the MoE bank.
#
# Builds a synthetic gate-less MoE (1 layer, 8 experts, top-2) whose Q4_K
# expert slab is larger than 2 MiB, then checks that the bank sizes its
# direct-I/O staging from that slab and not from the old 2 MiB default. The
# test build also runs the staging-2mib mutation, which restores 2 MiB.
#
# Required environment:
#   QUANTIZE_BIN    llama-quantize of the normal build
#   WORK_DIR        output directory on a filesystem that supports O_DIRECT
# Optional:
#   TRACE_TEST_BIN  moe_bank_trace against the LLAMA_MOE_BANK_TESTING build
#                   (default: $TEST_BUILD_DIR/bin/moe_bank_trace)
#   BUILD_DIR       normal build (default: $REPO_DIR/build-release)
#   TEST_BUILD_DIR  test build (default: $REPO_DIR/build-banktest)
#   PYTHON          python with gguf-py importable (default: python3)
#   REPO_DIR        llama.cpp checkout (default: two levels above this script)
#
# Exit 0 only if the slab-sized staging is seen and the mutation is detected.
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
TRACE_TEST_BIN="${TRACE_TEST_BIN:-$TEST_BUILD_DIR/bin/moe_bank_trace}"
[ -x "$TRACE_TEST_BIN" ] || { echo "TRACE_TEST_BIN is not executable: $TRACE_TEST_BIN (build the moe_bank_trace target)"; exit 2; }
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

# 256 * 16384 weights per expert, Q4_K row 144 B per 256 values -> 2.25 MiB slab
"$PYTHON" "$REPO_DIR/tests/moe-bank/make_layout_model.py" staging-f32.gguf ernie4_5-moe 1 256 16384 || exit 1
"$QUANTIZE_BIN" --pure staging-f32.gguf staging-q4.gguf Q4_K 4 > staging-quantize.log 2>&1 || {
    echo "FAIL staging: quantize"; exit 1; }
rm -f staging-f32.gguf

COMMON=(--prompts "$WORK_DIR/prompts" --mode logits --hook off --limit 1
        --n-predict 1 --max-prompt-tokens 16 --n-ctx 128 --repack off
        --moe-experts-ondisk on --moe-bank-slots 2 --threads 2)

run() { # name command...
    local name=$1; shift
    "$@" > "$name.log" 2>&1
    echo "$?" > "$name.exit"
}

check_staging() { # name log
    local name=$1 log=$2
    local line
    line=$(grep -o 'staging [0-9.]* MiB per read, largest expert [0-9.]* MiB' "$log" | tail -1)
    if [ -z "$line" ]; then
        fail "$name: staging line missing"; return
    fi
    local stage slab
    stage=$(sed -n 's/staging \([0-9.]*\) MiB.*/\1/p' <<<"$line")
    slab=$(sed -n 's/.*largest expert \([0-9.]*\) MiB.*/\1/p' <<<"$line")
    if awk -v s="$stage" -v l="$slab" 'BEGIN { exit !(s + 0 >= l + 0) }'; then
        pass "$name: staging ${stage} MiB covers the ${slab} MiB expert slab"
    else
        fail "$name: staging ${stage} MiB is smaller than the ${slab} MiB expert slab"
    fi
}

run clean "$TRACE_TEST_BIN" --model staging-q4.gguf --out clean "${COMMON[@]}"
if [ "$(cat clean.exit)" != 0 ]; then
    fail "clean: exit=$(cat clean.exit)"
else
    check_staging clean clean.log
fi

mut="mut-2mib"
run "$mut" env LLAMA_MOE_BANK_TEST_MODE=staging-2mib "$TRACE_TEST_BIN" \
    --model staging-q4.gguf --out "$mut" "${COMMON[@]}"
if [ "$(cat "$mut.exit")" != 0 ] && grep -q "staging-2mib is .* smaller than the largest expert" "$mut.log"; then
    pass "$mut: 2 MiB staging refused with its own message"
else
    fail "$mut: exit=$(cat "$mut.exit"), message missing"
fi

echo "staging failures=$FAIL"
[ "$FAIL" -eq 0 ]
