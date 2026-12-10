#!/usr/bin/env bash
# Usage: bash verify-moe-ssd-sync.sh <plain-binary> [<asan-binary>]
# Writes verify.log. Exit 0 only if every expectation below holds.
BIN="${1:?plain binary}"; ASAN="${2:-}"
LOG=verify.log; : > "$LOG"; FAILS=0
run() { # name, expected_exit, regex, args...
  local name=$1 want=$2 rx=$3; shift 3
  local out rc
  out=$("$BIN" "$@" 2>&1); rc=$?
  { echo "### $name  (args: $*)  exit=$rc"; echo "$out"; echo; } >> "$LOG"
  if [ "$rc" -ne "$want" ]; then echo "FAIL $name: exit $rc, wanted $want"; FAILS=$((FAILS+1)); return; fi
  if ! grep -Eq "$rx" <<<"$out"; then echo "FAIL $name: output lacks /$rx/"; FAILS=$((FAILS+1)); return; fi
  echo "ok   $name"
}
run normal-all      0 'ALL CHECKS PASSED'                              --case=all
run seq-counters    0 'case seq: checks=[1-9][0-9]* hits=4 misses=12 evictions=4 ok' --case=seq
run batch-counters  0 'case batch: checks=[1-9][0-9]* hits=0 misses=8 evictions=0 ok' --case=batch
run over-capacity   0 'OVER-CAPACITY: 10 unique experts > 8 slots'     --case=over
run mut-skip        1 'CHECK-SLOTS FAILED \(mode=skip\)'               --case=all --mutate=skip
run mut-late        1 'CHECK-SLOTS FAILED \(mode=late\)'               --case=all --mutate=late
run mut-bankfill    1 'CHECK-BANKBYTES FAILED \(mode=skip-bank-fill\)' --case=all --mutate=skip-bank-fill
run mut-perturb     1 'CHECK-OUTPUT FAILED \(mode=perturb\)'           --case=all --mutate=perturb
run mut-noinval     1 'CHECK-INVARIANT FAILED \(mode=no-invalidate\)'  --case=all --mutate=no-invalidate
run mut-ref         1 'CHECK-OUTPUT FAILED \(mode=ref\)'               --case=all --mutate=ref
if [ -n "$ASAN" ]; then
  out=$(ASAN_OPTIONS=detect_leaks=1:abort_on_error=0 "$ASAN" --case=all 2>&1); rc=$?
  { echo "### asan normal exit=$rc"; echo "$out"; } >> "$LOG"
  if [ $rc -eq 0 ] && ! grep -q 'Sanitizer' <<<"$out"; then echo "ok   asan-normal (leaks on)"; else echo "FAIL asan-normal"; FAILS=$((FAILS+1)); fi
  for m in skip late perturb no-invalidate; do
    out=$(ASAN_OPTIONS=detect_leaks=1 "$ASAN" --case=all --mutate=$m 2>&1); rc=$?
    { echo "### asan $m exit=$rc"; echo "$out"; } >> "$LOG"
    if [ $rc -eq 1 ] && ! grep -q 'Sanitizer' <<<"$out"; then echo "ok   asan-$m (clean failure, no leak)"; else echo "FAIL asan-$m"; FAILS=$((FAILS+1)); fi
  done
fi
echo "failures=$FAILS (details in $LOG)"; [ "$FAILS" -eq 0 ]
