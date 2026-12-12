#!/usr/bin/env python3
"""Compare dumped MoE bank slots with the expert bytes in the GGUF file.

Usage:
  moe_bank_slot_bytes.py <model.gguf> <dump-dir>

The dump dir is written by a LLAMA_MOE_BANK_TESTING build with
LLAMA_MOE_BANK_TEST_MODE=dump and LLAMA_MOE_BANK_DUMP_DIR set. Each file holds,
per layer and resident slot, the expert id, the kind index, the byte count and
the bytes. The model file holds the same bytes at the tensor data offset plus
the expert stride.
"""
import os
import struct
import sys

NAMES = ["ffn_up_exps", "ffn_gate_exps", "ffn_down_exps", "ffn_gate_up_exps"]


def repo_root():
    here = os.path.dirname(os.path.abspath(__file__))
    return os.environ.get("REPO") or os.path.dirname(os.path.dirname(here))


def read_dump(path):
    out = []
    with open(path, "rb") as f:
        if f.read(8) != b"BANKDP01":
            raise ValueError("bad dump magic")
        il, n_slots, n_expert = struct.unpack("<iii", f.read(12))
        while True:
            head = f.read(16)
            if not head:
                break
            if len(head) != 16:
                raise ValueError("short entry header")
            expert, kind, nbytes = struct.unpack("<iiq", head)
            data = f.read(nbytes)
            if len(data) != nbytes:
                raise ValueError("short entry data")
            out.append((il, n_slots, n_expert, expert, kind, nbytes, data))
    return out


def main(model, dump_dir):
    sys.path.insert(0, os.path.join(repo_root(), "gguf-py"))
    from gguf import GGUFReader  # noqa: E402

    r = GGUFReader(model)
    off = {}
    for t in r.tensors:
        if not t.name.startswith("blk."):
            continue
        name = t.name.rsplit(".", 1)[0]  # drop ".weight"
        base = name.rsplit(".", 1)[-1]
        if base not in NAMES:
            continue
        layer = int(name.split(".")[1])
        off[(layer, base)] = (int(t.data_offset), int(t.shape[-1]), int(t.n_bytes // int(t.shape[-1])))
    f = open(model, "rb")
    n_ent = 0
    n_bad = 0
    for fn in sorted(os.listdir(dump_dir)):
        if not fn.startswith("bank_L") or not fn.endswith(".bin"):
            continue
        for il, n_slots, n_expert, expert, kind, nbytes, data in read_dump(os.path.join(dump_dir, fn)):
            base = NAMES[kind]
            if (il, base) not in off:
                print("missing tensor %d %s" % (il, base))
                n_bad += 1
                continue
            start, n_experts, stride = off[(il, base)]
            if expert >= n_experts:
                print("expert %d out of range" % expert)
                n_bad += 1
                continue
            f.seek(start + expert * stride)
            want = f.read(nbytes)
            if want != data:
                print("MISMATCH layer %d kind %s slot expert %d (%d bytes)" % (il, base, expert, nbytes))
                n_bad += 1
            n_ent += 1
    f.close()
    print("dumped entries=%d mismatches=%d" % (n_ent, n_bad))
    print("SLOT BYTES %s" % ("OK" if n_ent > 0 and n_bad == 0 else "FAIL"))
    sys.exit(0 if n_ent > 0 and n_bad == 0 else 1)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
