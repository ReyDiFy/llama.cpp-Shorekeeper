#!/usr/bin/env python3
# Write a tiny F32 MoE GGUF for the bank layout tests.
#
#   make_layout_model.py <out.gguf> <granite_swa|ernie4_5-moe> [n_layer] [n_embd] [n_ff_exp]
#
# granite_swa carries a merged ffn_gate_up_exps tensor, ernie4_5-moe carries
# ffn_up_exps/ffn_down_exps without ffn_gate_exps. Both files have 4 layers,
# 8 experts and top-2 unless the optional sizes are given. Quantize the result
# with:
#   llama-quantize --pure in.gguf out.gguf Q4_K
#
# The olmoe.* keys are only for the trace harness, which reads them back.
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "gguf-py"))
from gguf import GGUFWriter, TokenType

N_EMBD = 256
N_HEAD = 4
N_HEAD_KV = 2
N_FF = 256
N_FF_EXP = 256
N_LAYER = 4
N_EXPERT = 8
N_USED = 2
N_VOCAB = 256
N_CTX = 256


def tokenizer(w: GGUFWriter) -> None:
    tokens = ["<unk>", "<s>", "</s>"]
    types = [TokenType.UNKNOWN, TokenType.CONTROL, TokenType.CONTROL]
    for c in "abcdefghijklmnopqrstuvwxyz":
        tokens.append(c)
        types.append(TokenType.NORMAL)
    while len(tokens) < N_VOCAB:
        tokens.append("<unused%d>" % len(tokens))
        types.append(TokenType.UNUSED)
    w.add_tokenizer_model("llama")
    w.add_token_list(tokens)
    w.add_token_scores([0.0] * len(tokens))
    w.add_token_types(types)
    w.add_bos_token_id(1)
    w.add_eos_token_id(2)
    w.add_unk_token_id(0)
    w.add_add_space_prefix(False)


def common(w: GGUFWriter) -> None:
    w.add_name("moe-bank-layout-test")
    w.add_context_length(N_CTX)
    w.add_embedding_length(N_EMBD)
    w.add_block_count(N_LAYER)
    w.add_feed_forward_length(N_FF)
    w.add_head_count(N_HEAD)
    w.add_head_count_kv(N_HEAD_KV)
    w.add_rope_dimension_count(N_EMBD // N_HEAD)
    w.add_rope_freq_base(10000.0)
    w.add_layer_norm_rms_eps(1e-5)
    w.add_expert_count(N_EXPERT)
    w.add_expert_used_count(N_USED)
    # read back by the trace harness
    w.add_uint32("olmoe.block_count", N_LAYER)
    w.add_uint32("olmoe.expert_count", N_EXPERT)
    w.add_uint32("olmoe.expert_used_count", N_USED)
    w.add_uint32("olmoe.embedding_length", N_EMBD)
    tokenizer(w)


def f32(x: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(x.astype(np.float32))


def build(path: str, arch: str) -> None:
    rng = np.random.default_rng(20261212)
    w = GGUFWriter(path, arch)
    common(w)

    if arch == "granite_swa":
        w.add_expert_feed_forward_length(N_FF_EXP)
        w.add_sliding_window(512)
        w.add_sliding_window_pattern([True] * N_LAYER)
        w.add_logit_scale(1.0)
        w.add_attention_scale(0.0)
    elif arch == "ernie4_5-moe":
        w.add_expert_feed_forward_length([N_FF_EXP] * N_LAYER)
        w.add_interleave_moe_layer_step(1)
        w.add_leading_dense_block_count(0)
    else:
        raise SystemExit("unknown arch " + arch)

    def add(name: str, x: np.ndarray) -> None:
        w.add_tensor(name, f32(x))

    add("token_embd.weight", rng.standard_normal((N_VOCAB, N_EMBD)) * 0.02)
    add("output_norm.weight", np.ones(N_EMBD))
    add("output.weight", rng.standard_normal((N_VOCAB, N_EMBD)) * 0.02)

    n_embd_q = N_EMBD
    n_embd_gqa = (N_EMBD // N_HEAD) * N_HEAD_KV
    for il in range(N_LAYER):
        p = "blk.%d." % il
        add(p + "attn_norm.weight", np.ones(N_EMBD))
        add(p + "attn_q.weight", rng.standard_normal((n_embd_q, N_EMBD)) * 0.02)
        add(p + "attn_k.weight", rng.standard_normal((n_embd_gqa, N_EMBD)) * 0.02)
        add(p + "attn_v.weight", rng.standard_normal((n_embd_gqa, N_EMBD)) * 0.02)
        add(p + "attn_output.weight", rng.standard_normal((N_EMBD, N_EMBD)) * 0.02)
        if arch == "granite_swa":
            add(p + "attn_sinks.weight", np.ones(N_HEAD))
        add(p + "ffn_norm.weight", np.ones(N_EMBD))
        add(p + "ffn_gate_inp.weight", rng.standard_normal((N_EXPERT, N_EMBD)) * 0.05)
        add(p + "ffn_down_exps.weight", rng.standard_normal((N_EXPERT, N_EMBD, N_FF_EXP)) * 0.05)
        if arch == "granite_swa":
            add(p + "ffn_gate_up_exps.weight", rng.standard_normal((N_EXPERT, 2 * N_FF_EXP, N_EMBD)) * 0.05)
        else:
            add(p + "ffn_up_exps.weight", rng.standard_normal((N_EXPERT, N_FF_EXP, N_EMBD)) * 0.05)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


if __name__ == "__main__":
    if len(sys.argv) < 3 or len(sys.argv) > 6:
        raise SystemExit("usage: make_layout_model.py <out.gguf> <granite_swa|ernie4_5-moe> [n_layer] [n_embd] [n_ff_exp]")
    path = sys.argv[1]
    arch = sys.argv[2]
    if len(sys.argv) >= 4:
        N_LAYER = int(sys.argv[3])
    if len(sys.argv) >= 5:
        N_EMBD = int(sys.argv[4])
    if len(sys.argv) >= 6:
        N_FF_EXP = int(sys.argv[5])
    if N_EMBD % N_HEAD != 0:
        raise SystemExit("n_embd must be divisible by n_head (%d)" % N_HEAD)
    build(path, arch)
