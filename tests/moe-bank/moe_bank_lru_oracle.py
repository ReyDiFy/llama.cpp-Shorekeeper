#!/usr/bin/env python3
"""Replay a recorded top-k through the MoE bank LRU rule and compare counters.

Usage:
  moe_bank_lru_oracle.py <trace-file> <bank-log> <n-expert> <n-layer> <n-slots>
                         [--skip-prefill-decode]

The trace is an MOETR01 dump from moe_bank_trace. The log must contain the bank
line "MoE bank: N hits, N misses, N evictions". The replay implements the rule
from the Phase 07 design, not the C++ code:

  - per layer, S slots, expert -> slot and slot -> expert maps
  - a hit is an expert whose slot still holds that expert; bump its stamp
  - a miss takes the first never-used slot, else the least recently used slot
    that holds no expert of the current token
  - an eviction invalidates the old expert's slot mapping

A prefill fill touches the bank only when its layer gets one token, because
build_layer() sets prefill = n_tokens > 1 and n_tokens == 1 selects the
per-layer bank. In a prefill batch that is the last layer, which is cropped to
the output token, so the trace shows it as a layer with a single row. The
replay derives those accesses from the trace: for each prompt, every phase 0
layer with exactly one row is a bank access, applied before that prompt's
decode tokens. One ubatch per prompt is assumed; moe_bank_trace rejects splits.

--skip-prefill-decode is the mutation for the test: it must make the replay
disagree with the bank counters.
"""
import re
import struct
import sys
from collections import Counter

import numpy as np


def read_trace(path):
    # the header carries the record widths, so the replay works for any model
    with open(path, "rb") as f:
        if f.read(8) != b"MOETR01\x00":
            sys.exit("bad trace magic")
        _version, n_layer, n_expert, n_used, n_embd, _rst = struct.unpack("<6i", f.read(24))
    rec = np.dtype([
        ("prompt", "<u4"), ("token", "<u4"), ("layer", "<u2"),
        ("phase", "<u1"), ("pad", "<u1"), ("nub", "<u2"), ("pad2", "<u2"),
        ("topk", "<i4", (n_used,)), ("logits", "<f4", (n_expert,)), ("hidden", "<u2", (n_embd,)),
    ])
    return np.fromfile(path, dtype=rec, offset=32), n_layer, n_expert, n_used, n_embd


class Bank:
    def __init__(self, n_expert, n_slots):
        self.E = n_expert
        self.S = n_slots
        self.slot_of = [-1] * n_expert
        self.slot_expert = [-1] * n_slots
        self.stamp = [0] * n_slots
        self.clock = 0
        self.n_filled = 0
        self.hits = self.misses = self.evictions = 0
        self.error = None

    def access_token(self, topk):
        uniq = []
        for e in topk:
            e = int(e)
            if e < 0 or e >= self.E:
                self.error = "expert %d outside [0,%d)" % (e, self.E)
                return
            if e not in uniq:
                uniq.append(e)
        if len(uniq) > self.S:
            self.error = "%d distinct experts > %d slots" % (len(uniq), self.S)
            return
        taken = [False] * self.S
        for e in uniq:
            s = self.slot_of[e]
            if s >= 0 and self.slot_expert[s] == e:
                self.clock += 1
                self.stamp[s] = self.clock
                self.hits += 1
                continue
            victim = -1
            if self.n_filled < self.S:
                victim = self.n_filled
                self.n_filled += 1
            else:
                best = None
                for c in range(self.S):
                    if taken[c]:
                        continue
                    if self.slot_expert[c] in uniq:
                        continue
                    if best is None or self.stamp[c] < best:
                        best = self.stamp[c]
                        victim = c
                if victim < 0:
                    self.error = "no slot to evict for expert %d" % e
                    return
                self.evictions += 1
            taken[victim] = True
            old = self.slot_expert[victim]
            if old >= 0:
                self.slot_of[old] = -1
            self.slot_expert[victim] = e
            self.slot_of[e] = victim
            self.clock += 1
            self.stamp[victim] = self.clock
            self.misses += 1


def prefill_bank_accesses(a):
    """Return {prompt: [(layer, topk), ...]} for prefill fills that used the bank.

    A layer whose prefill group holds one row ran with n_tokens == 1, so
    build_layer() chose the per-layer LRU bank instead of the scratch set.
    That covers the cropped last layer of a prefill batch and a one-token
    prompt. Trace order is layer order, which is also fill order.
    """
    pre = a[a["phase"] == 0]
    out = {}
    for prompt in sorted(set(int(x) for x in pre["prompt"])):
        rows = pre[pre["prompt"] == prompt]
        n_rows = Counter(int(r["layer"]) for r in rows)
        out[prompt] = [(int(r["layer"]), r["topk"]) for r in rows if n_rows[int(r["layer"])] == 1]
    return out


def main(path, log, n_expert, n_layer, n_slots, skip_prefill_decode=False):
    a, hdr_layer, hdr_expert, hdr_used, hdr_embd = read_trace(path)
    if (hdr_layer, hdr_expert) != (n_layer, n_expert):
        sys.exit("trace header has %d layers and %d experts, wanted %d and %d"
                 % (hdr_layer, hdr_expert, n_layer, n_expert))
    dec = a[(a["phase"] == 1)]
    tokens = sorted(set((int(r["prompt"]), int(r["token"])) for r in dec))
    banks = [Bank(n_expert, n_slots) for _ in range(n_layer)]
    prefill_accesses = prefill_bank_accesses(a)
    n_prefill_access = 0
    applied = set()
    for (prompt, token) in tokens:
        if prompt not in applied:
            applied.add(prompt)
            if not skip_prefill_decode:
                for lay, topk in prefill_accesses.get(prompt, ()):
                    banks[lay].access_token(topk)
                    if banks[lay].error:
                        sys.exit("replay prefill: %s" % banks[lay].error)
                    n_prefill_access += 1
        rows = dec[(dec["prompt"] == prompt) & (dec["token"] == token)]
        seen = set()
        for r in rows:
            lay = int(r["layer"])
            if lay in seen:
                sys.exit("duplicate layer %d for token %d" % (lay, token))
            seen.add(lay)
            banks[lay].access_token(r["topk"])
            if banks[lay].error:
                sys.exit("replay: %s" % banks[lay].error)
        if len(seen) != n_layer:
            sys.exit("token %d has %d layers, wanted %d" % (token, len(seen), n_layer))
    hits = sum(b.hits for b in banks)
    misses = sum(b.misses for b in banks)
    evictions = sum(b.evictions for b in banks)
    txt = open(log, "r", errors="replace").read()
    m = re.search(r"MoE bank: (\d+) hits, (\d+) misses, (\d+) evictions", txt)
    if m is None:
        sys.exit("no bank counter line in %s" % log)
    got = tuple(int(x) for x in m.groups())
    print("prefill bank accesses=%d%s" % (n_prefill_access,
          " (skipped by mutation)" if skip_prefill_decode else ""))
    print("replay hits=%d misses=%d evictions=%d" % (hits, misses, evictions))
    print("bank   hits=%d misses=%d evictions=%d" % got)
    ok = got == (hits, misses, evictions)
    print("LRU ORACLE %s" % ("OK" if ok else "FAIL"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    if len(sys.argv) not in (6, 7) or (len(sys.argv) == 7 and sys.argv[6] != "--skip-prefill-decode"):
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]),
         skip_prefill_decode=len(sys.argv) == 7)
