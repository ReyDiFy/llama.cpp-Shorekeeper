#!/usr/bin/env bash
# Usage: bash verify-moe-ssd-reader.sh <plain-binary> [<asan-binary>] [<tsan-binary>] [<release-binary>]
# Writes verify.log. Exit 0 only if every expectation below holds.
# The optional release binary is used only for --case=throughput-sweep.
BIN="${1:?plain binary}"; ASAN="${2:-}"; TSAN="${3:-}"; SWEEP="${4:-}"
LOG=verify.log
: > "$LOG"
FAILS=0

run() { # name, expected_exit, regex, args...
  local name=$1 want=$2 rx=$3; shift 3
  local out rc
  out=$("$BIN" "$@" 2>&1); rc=$?
  { echo "### $name  (args: $*)  exit=$rc"; echo "$out"; echo; } >> "$LOG"
  if [ "$rc" -ne "$want" ]; then echo "FAIL $name: exit $rc, wanted $want"; FAILS=$((FAILS+1)); return; fi
  if ! grep -Eq "$rx" <<<"$out"; then echo "FAIL $name: output lacks /$rx/"; FAILS=$((FAILS+1)); return; fi
  echo "ok   $name"
}

# Same as run(), but wraps the binary in a timeout so a hang fails the check.
run_to() { # timeout_sec, name, expected_exit, regex, args...
  local tmo=$1 name=$2 want=$3 rx=$4; shift 4
  local out rc
  out=$(timeout "$tmo" "$BIN" "$@" 2>&1); rc=$?
  { echo "### $name  (args: $*)  exit=$rc"; echo "$out"; echo; } >> "$LOG"
  if [ "$rc" -ne "$want" ]; then echo "FAIL $name: exit $rc, wanted $want"; FAILS=$((FAILS+1)); return; fi
  if ! grep -Eq "$rx" <<<"$out"; then echo "FAIL $name: output lacks /$rx/"; FAILS=$((FAILS+1)); return; fi
  echo "ok   $name"
}

FACTS="${FACTS:-/home/kuchibachisa/moe-ssd-bench/facts/model_facts_gptoss_mxfp4.json}"

# Normal cases (exit 0, output contains "ALL CHECKS PASSED")
run exact         0 'ALL CHECKS PASSED'                      --case=exact --facts="$FACTS"
run synthetic     0 'ALL CHECKS PASSED'                      --case=synthetic --size=64
run concurrency   0 'ALL CHECKS PASSED'                      --case=concurrency
run errors        0 'ALL CHECKS PASSED'                      --case=errors
run fallback      0 'ALL CHECKS PASSED'                      --case=fallback
run cache         0 'ALL CHECKS PASSED'                      --case=cache
run throughput    0 'ALL CHECKS PASSED'                      --case=throughput
run_to 20 eof-cross 0 'ALL CHECKS PASSED'                   --case=eof-cross
run_to 20 eof-short 0 'ALL CHECKS PASSED'                   --case=eof-short
run_to 20 eof-exact 0 'ALL CHECKS PASSED'                   --case=eof-exact
run_to 20 eof-start 0 'ALL CHECKS PASSED'                   --case=eof-start

# Mutation cases (exit 1, distinct mutation message per mode)
run mut-ignore-skew        1 'MUTATION DETECTED \(mode=ignore-skew\)'        --case=mutations --mutate=ignore-skew
run mut-no-pread-loop      1 'MUTATION DETECTED \(mode=no-pread-loop\)'      --case=mutations --mutate=no-pread-loop
run mut-fail-staging-alloc 1 'MUTATION DETECTED \(mode=fail-staging-alloc\)' --case=mutations --mutate=fail-staging-alloc
run_to 20 mut-eof-old-guard 1 'MUTATION DETECTED \(mode=eof-old-guard\)'    --case=mutations --mutate=eof-old-guard

# ASan runs
if [ -n "$ASAN" ]; then
  # Normal cases with ASan (should pass without sanitizer errors)
  for c in exact synthetic concurrency errors fallback cache throughput eof-cross eof-short eof-exact eof-start; do
    if [ "$c" = "exact" ]; then
      out=$(ASAN_OPTIONS=detect_leaks=1:abort_on_error=0 "$ASAN" --case=$c --facts="$FACTS" 2>&1); rc=$?
    elif [ "$c" = "synthetic" ]; then
      out=$(ASAN_OPTIONS=detect_leaks=1:abort_on_error=0 "$ASAN" --case=$c --size=64 2>&1); rc=$?
    else
      out=$(ASAN_OPTIONS=detect_leaks=1:abort_on_error=0 "$ASAN" --case=$c 2>&1); rc=$?
    fi
    { echo "### asan-$c exit=$rc"; echo "$out"; } >> "$LOG"
    if [ $rc -eq 0 ] && ! grep -q 'Sanitizer' <<<"$out"; then
      echo "ok   asan-$c (clean)"
    else
      echo "FAIL asan-$c"; FAILS=$((FAILS+1))
    fi
  done

  # Mutation cases with ASan (must exit 1 for their own reason, no leaks)
  for m in ignore-skew no-pread-loop fail-staging-alloc; do
    out=$(ASAN_OPTIONS=detect_leaks=1 "$ASAN" --case=mutations --mutate=$m 2>&1); rc=$?
    { echo "### asan-mut-$m exit=$rc"; echo "$out"; } >> "$LOG"
    if [ $rc -eq 1 ] && ! grep -q 'Sanitizer' <<<"$out" && grep -q "MUTATION DETECTED (mode=$m)" <<<"$out"; then
      echo "ok   asan-mut-$m (clean failure, no leak)"
    else
      echo "FAIL asan-mut-$m"; FAILS=$((FAILS+1))
    fi
  done
fi

# TSan runs (OpenMP must be off for TSan)
if [ -n "$TSAN" ]; then
  for c in exact synthetic concurrency errors fallback cache eof-cross eof-short eof-exact eof-start; do
    if [ "$c" = "exact" ]; then
      out=$(TSAN_OPTIONS=halt_on_error=0 "$TSAN" --case=$c --facts="$FACTS" 2>&1); rc=$?
    elif [ "$c" = "synthetic" ]; then
      out=$(TSAN_OPTIONS=halt_on_error=0 "$TSAN" --case=$c --size=64 2>&1); rc=$?
    else
      out=$(TSAN_OPTIONS=halt_on_error=0 "$TSAN" --case=$c 2>&1); rc=$?
    fi
    { echo "### tsan-$c exit=$rc"; echo "$out"; } >> "$LOG"
    if [ $rc -eq 0 ] && ! grep -q 'WARNING: ThreadSanitizer' <<<"$out"; then
      echo "ok   tsan-$c (clean)"
    else
      echo "FAIL tsan-$c"; FAILS=$((FAILS+1))
    fi
  done

  for m in ignore-skew no-pread-loop fail-staging-alloc; do
    out=$(TSAN_OPTIONS=halt_on_error=0 "$TSAN" --case=mutations --mutate=$m 2>&1); rc=$?
    { echo "### tsan-mut-$m exit=$rc"; echo "$out"; } >> "$LOG"
    if [ $rc -eq 1 ] && ! grep -q 'WARNING: ThreadSanitizer' <<<"$out" && grep -q "MUTATION DETECTED (mode=$m)" <<<"$out"; then
      echo "ok   tsan-mut-$m (clean failure, no race)"
    else
      echo "FAIL tsan-mut-$m"; FAILS=$((FAILS+1))
    fi
  done
fi

# Release-only throughput sweep (1/2/4/8 threads, cold, with fio ratio)
if [ -n "$SWEEP" ]; then
  out=$(timeout 900 "$SWEEP" --case=throughput-sweep --facts="$FACTS" 2>&1); rc=$?
  { echo "### throughput-sweep exit=$rc"; echo "$out"; } >> "$LOG"
  if [ $rc -eq 0 ] && grep -q 'ALL CHECKS PASSED' <<<"$out" && grep -q 'threads=8: min=' <<<"$out"; then
    echo "ok   throughput-sweep"
  else
    echo "FAIL throughput-sweep"; FAILS=$((FAILS+1))
  fi
fi

echo "failures=$FAILS (details in $LOG)"
[ "$FAILS" -eq 0 ]