"""Collect linear-layer inputs from small open models (CPU) for the minimal validation.

Granite-3.0-1B-A400M (MoE, 32 experts, top-8): for chosen layers, store the MoE input
(post-attention RMSNorm output, feeds router and every expert's gate_up_proj), the router
top-k indices, and the attention input (feeds q/k/v).
Qwen2.5-0.5B (dense): for chosen layers, store the input of mlp.down_proj (d = 4864) and
of self_attn.q_proj (d = 896).

Calibration pool: WikiText-2 train. Held-out: WikiText-2 test. Activations are saved in
float16 to <out>/<model>_L<layer>_<site>_<split>.npy.

usage: python experiments/collect_activations.py --model granite --data DATA_DIR \
         --out ACT_DIR --layers 4 12 20 --seqlen 512 --ncal 64 --nval 32
"""
import argparse
import glob
import os

import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODELS = {
    "granite": "ibm-granite/granite-3.0-1b-a400m-base",
    "qwen": "Qwen/Qwen2.5-0.5B",
}


def load_tokens(tok, path, nseq, seqlen, seed):
    text = "\n\n".join(pq.read_table(path).column("text").to_pylist())
    ids = tok(text, return_tensors="pt").input_ids[0]
    g = torch.Generator().manual_seed(seed)
    starts = torch.randint(0, len(ids) - seqlen - 1, (nseq,), generator=g)
    return torch.stack([ids[s:s + seqlen] for s in starts])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--layers", type=int, nargs="+", required=True)
    ap.add_argument("--seqlen", type=int, default=512)
    ap.add_argument("--ncal", type=int, default=64)
    ap.add_argument("--nval", type=int, default=32)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.set_grad_enabled(False)
    name = MODELS[a.model]
    tok = AutoTokenizer.from_pretrained(name, cache_dir=a.cache)
    model = AutoModelForCausalLM.from_pretrained(name, cache_dir=a.cache, dtype=torch.float32).eval()

    splits = {
        "cal": load_tokens(tok, glob.glob(os.path.join(a.data, "wt2_train.parquet"))[0], a.ncal, a.seqlen, 0),
        "val": load_tokens(tok, glob.glob(os.path.join(a.data, "wt2_test.parquet"))[0], a.nval, a.seqlen, 1),
    }
    for split, toks in splits.items():
        store = {}
        hooks = []

        def add(key, mod):
            def h(m, inp, out):
                x = inp[0]
                store.setdefault(key, []).append(x.reshape(-1, x.shape[-1]).to(torch.float16).numpy())
            hooks.append(mod.register_forward_hook(h))

        for L in a.layers:
            layer = model.model.layers[L]
            add(f"L{L}_attn", layer.self_attn.q_proj)
            if a.model == "granite":
                add(f"L{L}_moe", layer.block_sparse_moe)

                def htop(m, inp, out, L=L):  # router returns (logits, weights, indices)
                    store.setdefault(f"L{L}_topk", []).append(
                        out[2].reshape(-1, out[2].shape[-1]).numpy().astype(np.int16))
                hooks.append(layer.block_sparse_moe.router.register_forward_hook(htop))
            else:
                add(f"L{L}_down", layer.mlp.down_proj)
        for i in range(0, len(toks), 4):
            model(toks[i:i + 4])
            print(f"{split}: {min(i + 4, len(toks))}/{len(toks)}", flush=True)
        for hk in hooks:
            hk.remove()
        for k, v in store.items():
            np.save(os.path.join(a.out, f"{a.model}_{k}_{split}.npy"), np.concatenate(v))
        print("saved", split, {k: np.concatenate(v).shape for k, v in store.items()})


if __name__ == "__main__":
    main()
