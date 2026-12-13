#!/usr/bin/env bash
# Layout checks for the MoE bank: merged gate_up and gate-less up+down experts.
#
# Builds two small GGUFs (4 layers, 8 experts, top-2) with
# make_layout_model.py, quantizes them to Q4_K, then checks that the bank
# accepts both layouts and that flag-on logits match flag-off logits bit for
# bit. The test build also runs the gate-up-half mutation.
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
#
# Exit 0 only if every layout check passes.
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

mkdir -p "$WORK_DIR/prompts"
printf 'test\tp0\tp0.txt\n' > "$WORK_DIR/prompts/manifest.tsv"
printf 'abc' > "$WORK_DIR/prompts/p0.txt"
cd "$WORK_DIR" || exit 1

FAIL=0
pass() { echo "ok   $*"; }
fail() { echo "FAIL $*"; FAIL=$((FAIL+1)); }

# build the two fixtures, then quantize. The last expert tensor ends at or near
# EOF, so the bank reads a range that the direct reader rounds up past EOF.
"$PYTHON" "$REPO_DIR/tests/moe-bank/make_layout_model.py" merged-f32.gguf granite_swa || exit 1
"$PYTHON" "$REPO_DIR/tests/moe-bank/make_layout_model.py" gateless-f32.gguf ernie4_5-moe || exit 1
for m in merged gateless; do
    "$QUANTIZE_BIN" --pure "$m-f32.gguf" "$m-q4.gguf" Q4_K 4 > "$m-quantize.log" 2>&1 || {
        echo "FAIL $m: quantize"; exit 1; }
done

run() { # name command...
    local name=$1; shift
    "$@" > "$name.log" 2>&1
    echo "$?" > "$name.exit"
}

COMMON=(--prompts "$WORK_DIR/prompts" --mode logits --hook off --limit 1
        --n-predict 8 --max-prompt-tokens 16 --n-ctx 128 --repack off)

for m in merged gateless; do
    for t in 1 2; do
        ref="ref-$m-t$t"
        run "$ref" "$TRACE_BIN" --model "$m-q4.gguf" --threads "$t" \
            --moe-experts-ondisk off --moe-bank-slots 0 --out "$ref" "${COMMON[@]}"
        if [ "$(cat "$ref.exit")" != 0 ] || [ ! -s "$ref.final.bin" ]; then
            fail "$m threads=$t: reference run exit=$(cat "$ref.exit")"
            continue
        fi
        for s in 2 8; do
            on="bank-$m-t$t-s$s"
            run "$on" "$TRACE_BIN" --model "$m-q4.gguf" --threads "$t" \
                --moe-experts-ondisk on --moe-bank-slots "$s" --out "$on" "${COMMON[@]}"
            if [ "$(cat "$on.exit")" != 0 ]; then
                fail "$m threads=$t slots=$s: bank run exit=$(cat "$on.exit")"
            elif cmp -s "$ref.final.bin" "$on.final.bin"; then
                pass "$m threads=$t slots=$s: logits match flag-off"
            else
                fail "$m threads=$t slots=$s: logits differ from flag-off"
            fi
        done
    done
done

# only the tensors of the layout that is present are allocated:
# merged   down 36864 B + gate_up 73728 B per expert, 8 slots, 4 layers -> 3.38 MiB
# gateless down 36864 B + up     36864 B per expert, 8 slots, 4 layers -> 2.25 MiB
for m in merged gateless; do
    log="bank-$m-t2-s8.log"
    case "$m" in
        merged)   want="3.38 MiB bank + 0.84 MiB scratch" ;;
        gateless) want="2.25 MiB bank + 0.56 MiB scratch" ;;
    esac
    if grep -q "$want" "$log"; then
        pass "$m: bank holds only the tensors of its layout"
    else
        fail "$m: expected '$want' in $log"
    fi
done

# the mutation halves the merged gate_up slot, the bank must refuse the read
mut="mut-half"
run "$mut" env LLAMA_MOE_BANK_TEST_MODE=gate-up-half "$TRACE_TEST_BIN" \
    --model merged-q4.gguf --threads 2 --moe-experts-ondisk on --moe-bank-slots 8 \
    --out "$mut" "${COMMON[@]}"
if [ "$(cat "$mut.exit")" != 0 ] && grep -q "gate_up.*slot read is .* of .* bytes" "$mut.log"; then
    pass "gate-up-half: merged slot read refused with its own message"
else
    fail "gate-up-half: exit=$(cat "$mut.exit"), message missing"
fi

# without merged experts the hook must not fire
inert="mut-inert"
run "$inert" env LLAMA_MOE_BANK_TEST_MODE=gate-up-half "$TRACE_TEST_BIN" \
    --model gateless-q4.gguf --threads 2 --moe-experts-ondisk on --moe-bank-slots 8 \
    --out "$inert" "${COMMON[@]}"
if [ "$(cat "$inert.exit")" = 0 ] && cmp -s "ref-gateless-t2.final.bin" "$inert.final.bin"; then
    pass "gate-up-half: inert for gate-less experts"
else
    fail "gate-up-half: changed a gate-less run, exit=$(cat "$inert.exit")"
fi

echo "layout failures=$FAIL"
[ "$FAIL" -eq 0 ]
