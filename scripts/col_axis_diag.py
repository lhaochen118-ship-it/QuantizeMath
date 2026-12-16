"""Diagnostic for the int*_col ppl regression: measure relative state-quantization
error of row (per-N-row), column (per-P-col), g32 and rank-1 (row x col) scales on
real Mamba2 SSM states (end-of-window cache), plus outlier statistics per axis."""
import json, os, sys, torch, pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM
torch.set_grad_enabled(False)
size, T, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
name = f"AntonV/mamba2-{size}-hf"
tok = AutoTokenizer.from_pretrained(name); model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
text = "\n".join(pd.read_parquet(os.environ.get("CASSQ_DATA", "data") + "/wt2_test.parquet")["text"].tolist())
ids = tok(text, return_tensors="pt").input_ids[:, 10000:10000 + T]
o = model(ids, use_cache=True)
cache = o.cache_params
def q(x, axis_last, bits):          # symmetric RN, one scale per vector along last dim
    qm = 2 ** (bits - 1) - 1
    s = x.abs().amax(-1, keepdim=True).clamp_min(1e-30) / qm
    return torch.round(x / s) * s
def quant(h, kind, bits):           # h: (H, P, N)
    if kind == "row": return q(h, True, bits)
    if kind == "col": return q(h.transpose(1, 2), True, bits).transpose(1, 2)
    if kind == "g32":
        H, P, N = h.shape; return q(h.reshape(H, P, N // 32, 32), True, bits).reshape(H, P, N)
    if kind == "rank1":             # divide by sqrt of column absmax, quantize rows, multiply back
        c = h.abs().amax(1, keepdim=True).clamp_min(1e-30).sqrt()
        return q(h / c, True, bits) * c
    if kind == "rank1_g32":
        c = h.abs().amax(1, keepdim=True).clamp_min(1e-30).sqrt()
        return quant(h / c, "g32", bits) * c
rows = []

for li in range(len(model.backbone.layers)):
    h = cache.get_recurrent_state(li)[0].double()                       # (H, P, N)
    st = {"layer": li,
          "p_outlier": float((h.abs().amax((0, 2)).max() / h.abs().amax((0, 2)).median())),   # value channels
          "n_outlier": float((h.abs().amax((0, 1)).max() / h.abs().amax((0, 1)).median()))}   # state dims
    for bits in (8, 4):
        for k in ("row", "col", "g32", "rank1", "rank1_g32"):
            e = (quant(h, k, bits) - h).norm() / h.norm()
            st[f"int{bits}_{k}"] = float(e)
    rows.append(st)
with open(out, "w") as f:
    for r in rows: f.write(json.dumps(r) + "\n")
import statistics as S
keys = [k for k in rows[0] if k != "layer"]
print(json.dumps({k: round(S.median(r[k] for r in rows), 5) for k in keys}))
