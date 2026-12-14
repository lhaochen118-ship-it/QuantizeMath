import sys, os, json, torch, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kaggle"))
import qcal_e2e_gpu as G
from transformers import AutoConfig, AutoModelForCausalLM
torch.manual_seed(0)
# 1) batched GPTQ == simple reference (no lazy batch), per-channel and group
d, m = 256, 64
X = torch.randn(2000, d) @ torch.randn(d, d) / d ** .5
H = X.T @ X / 2000
W = torch.randn(2, m, d)
U = G.upper_chol_inv(G.damped(torch.stack([H, H]), 0.01))
def ref(W, U, bits, group):
    W = W.double().clone(); U = U.double(); maxq = 2 ** bits - 1; Q = torch.zeros_like(W)
    sc, z = G.qparams(W, maxq) if not group else (None, None)
    for t in range(W.shape[1]):
        if group and t % group == 0: sc, z = G.qparams(W[:, t:t + group], maxq)
        q = G.qdq(W[:, t:t + 1], sc, z, maxq); Q[:, t:t + 1] = q
        e = (W[:, t:t + 1] - q) / U[t, t]; W[:, t:] -= e * U[t:t + 1, t:]
    return Q
for group in [None, 128]:
    Q = G.gptq(W, U, 3, group)
    print("gptq vs ref", group, max((Q[b].double() - ref(W[b], U[b], 3, group)).abs().max().item() for b in range(2)))
# Lemma-1 check of lemma1_risk vs explicit
C = G.feedback(U[0]); print("lemma1", (((C @ H) * C).sum() / G.lemma1_risk(U[0].clone(), H)).item())
# 2) plumbing on tiny models
def tiny(name, **kw):
    cfg = AutoConfig.from_pretrained(name)
    for k, v in kw.items(): setattr(cfg, k, v)
    m = AutoModelForCausalLM.from_config(cfg).half().eval()
    os.makedirs(f"/tmp/qcal_tiny_test/{name.split('/')[1]}", exist_ok=True)
    return m
from transformers import Qwen2Config, OlmoeConfig
G.BS = 2; G.BIG_D = 100
def build(cfg):
    m = AutoModelForCausalLM.from_config(cfg, attn_implementation="sdpa").half().eval()
    m.config.use_cache = False
    return m
cfgs = {
 "qwen2": Qwen2Config(vocab_size=500, hidden_size=128, intermediate_size=384, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2),
 "olmoe": OlmoeConfig(vocab_size=500, hidden_size=128, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4, num_experts=8, num_experts_per_tok=2),
}
cal = torch.randint(0, 500, (16, 64)); ev = torch.randint(0, 500, (8, 64))
for nm, cfg in cfgs.items():
    torch.manual_seed(1); m = build(cfg)
    lay = m.model.layers[0]
    print(nm, "moe" if G.is_moe(lay) else "dense", type(lay.mlp.experts).__name__ if G.is_moe(lay) else "")
    if G.is_moe(lay):
        ex = G.Experts(lay.mlp, m.config); print("  experts list" if ex.list else "  experts fused", tuple(ex.gate_up().shape), tuple(ex.down().shape), "gate out", type(lay.mlp.gate(torch.randn(3,128).half())))
    sd = {k: v.clone() for k, v in m.state_dict().items()}
    print("  fp ppl", round(G.ppl(m, ev), 2))
    rc = {}
    for meth in ["rtn", "cv", "default", "stein_cv"]:
        m.load_state_dict(sd)
        recs = G.run_quant(m, cal, dict(method=meth, bits=4, group=32, ncal=16), rc)
        srcs = sorted(set(r["src"] for r in recs)) if recs else []
        print(f"  {meth:8s} ppl {G.ppl(m, ev):.2f} mats {len(recs)} srcs {srcs} rels {sorted(set(round(r['rel'],4) for r in recs))[:4]} s {[round(r['s'],3) for r in recs if r['s'] is not None][:3]}")
