"""End-to-end check on a small MoE (Granite-3.0-1B-A400M, CPU): WikiText-2 perplexity after
quantizing every decoder linear weight (attention q/k/v/o and all expert gate_up/down) with
  * RTN,
  * GPTQ with the default damping (1% of mean diagonal),
  * GPTQ with calibration-only CV damping (Theorem 1 estimator, per matrix).
Layers are quantized sequentially (inputs of layer l come from the already-quantized
layers < l), as in GPTQ. Symmetric per-output-row absmax grid.

usage: python experiments/e2e_moe_ppl.py --data DATA --cache HF --bits 3 --ncal 8 --method cv
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from qcalib.torch_ops import DT, cv_choose, damped, gptq, rtn  # noqa: E402

NAME = "ibm-granite/granite-3.0-1b-a400m-base"
RELS = [1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]
torch.set_grad_enabled(False)


class Stop(Exception):
    pass


def tokens(tok, path, nseq, seqlen, seed):
    text = "\n\n".join(pq.read_table(path).column("text").to_pylist())
    ids = tok(text, return_tensors="pt").input_ids[0]
    if nseq is None:  # contiguous evaluation chunks
        n = len(ids) // seqlen
        return ids[: n * seqlen].view(n, seqlen)
    g = torch.Generator().manual_seed(seed)
    st = torch.randint(0, len(ids) - seqlen - 1, (nseq,), generator=g)
    return torch.stack([ids[s:s + seqlen] for s in st])


def ppl(model, toks, bs=4):
    nll, cnt = 0.0, 0
    for i in range(0, len(toks), bs):
        x = toks[i:i + bs]
        out = model(x, labels=x)
        nll += out.loss.item() * x.numel()
        cnt += x.numel()
    return float(np.exp(nll / cnt))


def capture_layer(model, l, cal, bs=4):
    lay = model.model.layers[l]
    st = {}

    def h(key):
        def f(m, inp, out):
            st.setdefault(key, []).append(inp[0].reshape(-1, inp[0].shape[-1]).clone())
        return f

    def htop(m, inp, out):
        st.setdefault("topk", []).append(out[2].reshape(-1, out[2].shape[-1]).clone())

    def hstop(m, inp, out):
        raise Stop

    hs = [lay.self_attn.q_proj.register_forward_hook(h("qkv")),
          lay.self_attn.o_proj.register_forward_hook(h("o")),
          lay.block_sparse_moe.register_forward_hook(h("moe")),
          lay.block_sparse_moe.router.register_forward_hook(htop),
          lay.register_forward_hook(hstop)]
    for i in range(0, len(cal), bs):
        try:
            model(cal[i:i + bs])
        except Stop:
            pass
    for x in hs:
        x.remove()
    return {k: torch.cat(v) for k, v in st.items()}


def quant_matrix(W, X, method, bits, log, groups=None):
    if method == "rtn":
        return rtn(W, bits).to(W.dtype)
    X = X.to(DT)
    H = X.T @ X / X.shape[0]
    rel = 1e-2
    if method in ("cv", "cv_seq"):
        # cv: rows split into folds at random (token level); cv_seq: whole calibration sequences per fold
        g = groups if method == "cv_seq" else None
        rel = cv_choose(X, RELS, folds=3, groups=g)[0] if X.shape[0] >= 24 else 1.0
    log.append(dict(n=X.shape[0], d=W.shape[1], rel=rel))
    return gptq(W, damped(H, rel), bits).to(W.dtype)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--bits", type=int, default=3)
    ap.add_argument("--ncal", type=int, default=8)
    ap.add_argument("--seqlen", type=int, default=512)
    ap.add_argument("--neval", type=int, default=40)
    ap.add_argument("--method", choices=["fp", "rtn", "default", "cv", "cv_seq"], required=True)
    ap.add_argument("--out", default="experiments/results/e2e.jsonl")
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(NAME, cache_dir=a.cache)
    model = AutoModelForCausalLM.from_pretrained(NAME, cache_dir=a.cache, dtype=torch.float32).eval()
    cal = tokens(tok, os.path.join(a.data, "wt2_train.parquet"), a.ncal, a.seqlen, 0)
    ev = tokens(tok, os.path.join(a.data, "wt2_test.parquet"), None, a.seqlen, 0)[: a.neval]
    t0 = time.time()
    log = []
    if a.method != "fp":
        for l in range(len(model.model.layers)):
            lay = model.model.layers[l]
            S = capture_layer(model, l, cal) if a.method != "rtn" else {}
            seq = torch.arange(len(cal) * a.seqlen) // a.seqlen  # calibration sequence of each token row
            att = lay.self_attn
            for nm in ["q_proj", "k_proj", "v_proj", "o_proj"]:
                lin = getattr(att, nm)
                X = S.get("o" if nm == "o_proj" else "qkv")
                lin.weight.data = quant_matrix(lin.weight.data, X, a.method, a.bits, log, seq)
            ex = lay.block_sparse_moe.experts
            for e in range(ex.gate_up_proj.shape[0]):
                if a.method == "rtn":
                    Xe = De = ge = None
                else:
                    sel = (S["topk"] == e).any(1)
                    Xe, ge = S["moe"][sel], seq[sel]
                    g, u = (Xe @ ex.gate_up_proj[e].T).chunk(2, dim=-1)
                    De = torch.nn.functional.silu(g) * u
                    if Xe.shape[0] == 0:
                        Xe = De = None
                m_e = a.method if Xe is not None else "rtn"
                if Xe is None:
                    ge = None
                ex.down_proj.data[e] = quant_matrix(ex.down_proj[e], De, m_e, a.bits, log, ge)
                ex.gate_up_proj.data[e] = quant_matrix(ex.gate_up_proj[e], Xe, m_e, a.bits, log, ge)
            print(f"layer {l} done ({time.time() - t0:.0f}s)", flush=True)
    p = ppl(model, ev)
    rec = dict(method=a.method, bits=a.bits, ncal=a.ncal, seqlen=a.seqlen, neval=a.neval, ppl=p,
               secs=time.time() - t0,
               mean_rel=float(np.mean([r["rel"] for r in log])) if log else None,
               frac_n_lt_d=float(np.mean([r["n"] < r["d"] for r in log])) if log else None)
    print(rec, flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    with open(a.out.replace(".jsonl", f"_{a.method}_b{a.bits}_n{a.ncal}_dampinglog.json"), "w") as f:
        json.dump(log, f)


if __name__ == "__main__":
    main()
