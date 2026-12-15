"""Tiny CPU test of the prec="fp32" / diag / rel_init paths of experiments/kaggle/qcal_e2e_gpu.py.

    python experiments/tests/tiny_prec_test.py

Checks: (1) fp32 mode leaves quantized layers stored in bf16 and the FP model in fp16;
(2) fp16 and fp32 runs of the same job give close perplexities; (3) diag records exist;
(4) a preloaded damping dict is used (src == "cache") and reproduces the CV run.
"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kaggle"))
import qcal_e2e_gpu as G  # noqa: E402
from transformers import AutoModelForCausalLM, Qwen2Config  # noqa: E402

G.BS = 2
G.BIG_D = 100
cfg = Qwen2Config(vocab_size=500, hidden_size=128, intermediate_size=384, num_hidden_layers=2,
                  num_attention_heads=4, num_key_value_heads=2)
cal = torch.randint(0, 500, (16, 64), generator=torch.Generator().manual_seed(0))
ev = torch.randint(0, 500, (8, 64), generator=torch.Generator().manual_seed(1))


def build():
    torch.manual_seed(1)
    m = AutoModelForCausalLM.from_config(cfg, attn_implementation="sdpa").half().eval()
    m.config.use_cache = False
    return m


def setprec(fp32):
    G.DT, G.QSTORE = (torch.float32, torch.bfloat16) if fp32 else (None, torch.float16)


out = {}
for fp32 in (False, True):
    setprec(fp32)
    m = build()
    for mod in (m.model.embed_tokens, m.model.norm, m.lm_head):
        mod.to(G.DEV0) if G.DT is None else mod.to(G.DEV0, G.DT)
    out[("fp", fp32)] = G.ppl(m, ev)
    assert m.model.layers[0].self_attn.q_proj.weight.dtype == torch.float16
    m = build()
    for mod in (m.model.embed_tokens, m.model.norm, m.lm_head):
        mod.to(G.DEV0) if G.DT is None else mod.to(G.DEV0, G.DT)
    diag, rc = [], {}
    recs = G.run_quant(m, cal, dict(method="default", bits=3, group=32, ncal=16), rc, diag)
    out[("default", fp32)] = G.ppl(m, ev)
    want = torch.bfloat16 if fp32 else torch.float16
    assert m.model.layers[1].mlp.down_proj.weight.dtype == want, m.model.layers[1].mlp.down_proj.weight.dtype
    assert any("qmax" in r for r in diag) and any(r["m"].endswith(":out") for r in diag)
    assert all(r["q_over_fp16"] == 0 for r in diag if "qmax" in r)
print({f"{k[0]}{'_fp32' if k[1] else '_fp16'}": round(v, 4) for k, v in out.items()})
for k in ("fp", "default"):
    assert abs(out[(k, True)] / out[(k, False)] - 1) < 0.02, k

# rel_init: preload the damping chosen by a cv run and check it is reused exactly
setprec(False)
m = build()
rc = {}
recs_cv = G.run_quant(m, cal, dict(method="cv", bits=4, group=32, ncal=16), rc)
p_cv = G.ppl(m, ev)
pre = {r["m"]: r["rel"] for r in recs_cv}
m = build()
rc2 = {k: torch.tensor([v]) for k, v in pre.items()}
recs2 = G.run_quant(m, cal, dict(method="cv", bits=4, group=32, ncal=16), rc2)
p2 = G.ppl(m, ev)
assert all(r["src"] == "cache" for r in recs2)
assert [r["rel"] for r in recs2] == [r["rel"] for r in recs_cv]
print("cv", round(p_cv, 4), "cv from preloaded damping", round(p2, 4))
assert abs(p2 - p_cv) < 1e-3
print("OK")
