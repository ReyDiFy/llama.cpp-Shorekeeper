#!/bin/bash
# Checks the prefill rule of moe_bank_lru_oracle.py on a synthetic trace.
# No model is needed: the trace and the bank log are written here.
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
    echo "$(basename "$0") is a fast-tier script (got $TIER)" >&2
    exit 2
fi

HERE=$(cd "$(dirname "$0")" && pwd)
WORK=${WORK_DIR:-${TMPDIR:-/tmp}/moe-bank-lru.$$}
mkdir -p "$WORK" || exit 2

python3 - "$WORK" <<'EOF'
import struct
import sys

work = sys.argv[1]
n_layer, n_expert, n_used, n_embd = 2, 4, 2, 1

def row(f, prompt, token, layer, phase, nub, topk):
    rec = struct.pack("<IIHBBHH", prompt, token, layer, phase, 0, nub, 0)
    rec += struct.pack("<%di" % n_used, *topk)
    rec += struct.pack("<%df" % n_expert, *([0.0] * n_expert))
    rec += struct.pack("<%dH" % n_embd, 0)
    assert len(rec) == 16 + 4 * n_used + 4 * n_expert + 2 * n_embd, len(rec)
    f.write(rec)

with open(work + "/trace.bin", "wb") as f:
    f.write(b"MOETR01\x00")
    f.write(struct.pack("<6i", 1, n_layer, n_expert, n_used, n_embd, 0))
    # prefill of 3 tokens: layer 0 sees all tokens, layer 1 only the output token
    for token, topk in enumerate([(0, 1), (2, 3), (0, 1)]):
        row(f, 0, token, 0, 0, 3, topk)
    row(f, 0, 2, 1, 0, 3, (0, 1))
    # decode of one token: layer 1 hits the experts its prefill fill left behind
    row(f, 0, 3, 0, 1, 1, (0, 1))
    row(f, 0, 3, 1, 1, 1, (0, 1))
EOF

printf 'MoE bank: 2 hits, 4 misses, 0 evictions, 0.00 MiB read\n' > "$WORK/bank.log"

fail=0

out=$(python3 "$HERE/moe_bank_lru_oracle.py" "$WORK/trace.bin" "$WORK/bank.log" 4 2 2) || fail=1
echo "$out"
echo "$out" | grep -q "^prefill bank accesses=1$" || fail=1
echo "$out" | grep -q "^replay hits=2 misses=4 evictions=0$" || fail=1
echo "$out" | grep -q "^LRU ORACLE OK$" || fail=1

out=$(python3 "$HERE/moe_bank_lru_oracle.py" "$WORK/trace.bin" "$WORK/bank.log" 4 2 2 --skip-prefill-decode)
rc=$?
echo "mutation rc=$rc"
echo "$out"
[ "$rc" -eq 1 ] || fail=1
echo "$out" | grep -q "^replay hits=0 misses=4 evictions=0$" || fail=1
echo "$out" | grep -q "^LRU ORACLE FAIL$" || fail=1

if [ "$fail" -eq 0 ]; then
    echo "LRU ORACLE TEST OK"
    exit 0
fi
echo "LRU ORACLE TEST FAIL"
exit 1
