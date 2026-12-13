#!/usr/bin/env bash
# MXFP4 expert checks for the MoE bank.
#
# Builds the same two small GGUFs as the layout checks (4 layers, 8 experts,
# top-2, n_embd 256) and quantizes them with the llama.cpp quantizer to
# MXFP4_MOE, so the expert tensors become MXFP4 and the rest Q8_0. Then checks
# that the bank accepts MXFP4 and that flag-on logits match flag-off logits bit
# for bit. The test build also runs the no-mxfp4 mutation, which removes MXFP4
# from the accepted table; the init must then refuse the file.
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
# Exit 0 only if every MXFP4 check passes.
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

# F32 fixture -> MXFP4_MOE: expert tensors MXFP4, other tensors Q8_0
"$PYTHON" "$REPO_DIR/tests/moe-bank/make_layout_model.py" merged-f32.gguf granite_swa || exit 1
"$PYTHON" "$REPO_DIR/tests/moe-bank/make_layout_model.py" gateless-f32.gguf ernie4_5-moe || exit 1
for m in merged gateless; do
    "$QUANTIZE_BIN" "$m-f32.gguf" "$m-mxfp4.gguf" MXFP4_MOE 4 > "$m-quantize.log" 2>&1 || {
        echo "FAIL $m: quantize"; exit 1; }
done

# the fixture must really carry MXFP4 experts, not just a MXFP4 file type
"$PYTHON" - "$REPO_DIR" merged-mxfp4.gguf gateless-mxfp4.gguf <<'EOF' || exit 1
import sys
sys.path.insert(0, sys.argv[1] + "/gguf-py")
from gguf import GGUFReader
for path in sys.argv[2:]:
    reader = GGUFReader(path)
    experts = [t for t in reader.tensors if "_exps." in t.name]
    if len(experts) != 8:
        sys.exit("%s: expected 8 expert tensors, found %d" % (path, len(experts)))
    bad = [t.name for t in experts if t.tensor_type.name != "MXFP4"]
    if bad:
        sys.exit("%s: not MXFP4: %s" % (path, ", ".join(bad)))
EOF
pass "fixture: 8 MXFP4 expert tensors in each file"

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
        run "$ref" "$TRACE_BIN" --model "$m-mxfp4.gguf" --threads "$t" \
            --moe-experts-ondisk off --moe-bank-slots 0 --out "$ref" "${COMMON[@]}"
        if [ "$(cat "$ref.exit")" != 0 ] || [ ! -s "$ref.final.bin" ]; then
            fail "$m threads=$t: reference run exit=$(cat "$ref.exit")"
            continue
        fi
        for s in 2 8; do
            on="bank-$m-t$t-s$s"
            run "$on" "$TRACE_BIN" --model "$m-mxfp4.gguf" --threads "$t" \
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

# with S=8 the merged bank holds 8 slots x 4 layers of down+gate_up MXFP4
log="bank-merged-t2-s8.log"
if grep -q "8 slots per layer, 4 of 4 layers, 3.19 MiB bank + 0.80 MiB scratch" "$log"; then
    pass "merged: MXFP4 block sizes in the bank and scratch sizes"
else
    fail "merged: expected the MXFP4 S=8 bank line in $log"
fi

# the test build accepts MXFP4 when the mutation is not set
clean="testbuild-clean"
run "$clean" "$TRACE_TEST_BIN" --model merged-mxfp4.gguf --threads 1 \
    --moe-experts-ondisk on --moe-bank-slots 2 --out "$clean" "${COMMON[@]}"
if [ "$(cat "$clean.exit")" = 0 ] && cmp -s "ref-merged-t1.final.bin" "$clean.final.bin"; then
    pass "test build without mutation: MXFP4 accepted, logits match"
else
    fail "test build without mutation: exit=$(cat "$clean.exit")"
fi

# removing MXFP4 from the accepted table must refuse the file at init
for m in merged gateless; do
    mut="mut-no-mxfp4-$m"
    run "$mut" env LLAMA_MOE_BANK_TEST_MODE=no-mxfp4 "$TRACE_TEST_BIN" \
        --model "$m-mxfp4.gguf" --threads 1 --moe-experts-ondisk on \
        --moe-bank-slots 2 --out "$mut" "${COMMON[@]}"
    if [ "$(cat "$mut.exit")" != 0 ] && grep -q "does not support mxfp4 experts" "$mut.log"; then
        pass "no-mxfp4 $m: refused with the type message"
    else
        fail "no-mxfp4 $m: exit=$(cat "$mut.exit"), type message missing"
    fi
done

echo "mxfp4 failures=$FAIL"
[ "$FAIL" -eq 0 ]
