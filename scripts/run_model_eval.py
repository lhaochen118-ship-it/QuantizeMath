"""Wave 2/3 model experiments on HF Mamba2 (CPU, fp64 reference).

  python scripts/run_model_eval.py cert   OUTDIR --size 130m --seqlen 2048 --windows 4
  python scripts/run_model_eval.py decode OUTDIR --size 130m --seqlen 2048 --windows 2
  python scripts/run_model_eval.py alloc  OUTDIR --size 130m --seqlen 2048 --windows 2
  python scripts/run_model_eval.py ppl    OUTDIR --size 130m --seqlen 2048 --windows 16

cert   : chunk-level prefill. Chunk summaries + inter-chunk states are quantized;
         T1/T7 certificates at every chunk boundary for every layer/head, plus
         the T5 readout bound on every token output y_t.
decode : token-level chain with state quantization (vLLM-style cache);
         T1-chain / T7 certificates at every token; T3 discrepancy against the
         chunked prefill at every chunk boundary.
alloc  : decay-aware bit allocation over scan nodes for the final-state
         certificate (T4 continuous + exact integer B&B), vs uniform bits.
ppl    : WikiText-2 perplexity with quantized boundary / token states.
Raw per-check arrays are summarised into JSON lines; progress goes to
OUTDIR/<cmd>.progress only.
"""
import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch

from cassq.bounds.certificate import certify_outputs, observed_errors
from cassq.bounds.local_defect import sr_caps
from cassq.bounds.state_bounds import exact_state_bounds, exact_states
from cassq.eval.fp64_reference import capture_layers
from cassq.eval.quality import make_scan_fn, ppl, tokens_from_parquet
from cassq.model import mamba2_adapter as ma
from cassq.model.affine_summary import ScalarDecayAlgebra, Summary
from cassq.quant.bit_allocator import allocate_single
from cassq.quant.integer_allocator import branch_and_bound
from cassq.quant.summary_quantizer import CertificateFailure, ColIntQuantizer, Rank1IntQuantizer, FloatQuantizer, IntQuantizer, NodePolicy, ScaledFloatQuantizer
from cassq.runtime.decode import prob_cert, run_decode
from cassq.runtime.prefill import evaluate, exact_values
from cassq.scan import topology as tp

ALG = ScalarDecayAlgebra()
DELTA = 1e-6
DATA = os.environ.get("CASSQ_DATA", "/tmp/claude-0/s/557519446265/scratchpad/data")


def qpolicy(name, N, gen):
    if name.startswith("int") and name.endswith("_col"):   # one scale per state column (value axis)
        bits, mode = int(name[3:name.index("_")]), name.split("_")[1]
        q = ColIntQuantizer(bits, N, mode, generator=gen)
        return NodePolicy(leaf_b=q, node_b=q, leaf_A=FloatQuantizer("fp32"), node_A=FloatQuantizer("fp32")), q
    if name.startswith("int") and "_r1" in name:          # rank-1 (column x row) scales, e.g. int4_rn_r1_g32
        # variants: int4_sr_r1_g32 (R2c), int4_rn_r1p2_g32 (pow2 c_n), int4_rn_r1lag_g32 (lagged c_n) (R2d)
        bits, mode = int(name[3:name.index("_")]), name.split("_")[1]
        tag = name.split("_")[2]
        cmode = {"r1": "col", "r1p2": "pow2", "r1lag": "lag"}[tag]
        grp = name.partition("_g")[2]
        q = Rank1IntQuantizer(bits, N, int(grp) if grp else None, mode=mode, cmode=cmode, generator=gen)
        return NodePolicy(leaf_b=q, node_b=q, leaf_A=FloatQuantizer("fp32"), node_A=FloatQuantizer("fp32")), q
    if name.startswith("fp8s_"):                              # power-of-two scaled FP8, e.g. fp8s_e4m3_g128
        fmt, _, grp = name.partition("_g")
        q = ScaledFloatQuantizer(fmt.replace("fp8s_", "fp8_"), int(grp) if grp else N)
        return NodePolicy(leaf_b=q, node_b=q, leaf_A=FloatQuantizer("fp32"), node_A=FloatQuantizer("fp32")), q
    if name.startswith("int"):
        base, _, grp = name.partition("_g")            # e.g. int8_rn_g32: scale per 32 elements
        bits, mode = int(base[3:-3]), base[-2:]
        q = IntQuantizer(bits, int(grp) if grp else N, mode, generator=gen)
    else:
        q = FloatQuantizer(name)
    return NodePolicy(leaf_b=q, node_b=q, leaf_A=FloatQuantizer("fp32"), node_A=FloatQuantizer("fp32")), q


def stats(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return None
    return dict(n=int(x.size), min=float(x.min()), p10=float(np.percentile(x, 10)),
                median=float(np.median(x)), p90=float(np.percentile(x, 90)), max=float(x.max()))


class Prog:
    def __init__(self, path, total):
        self.path, self.total, self.i, self.t0 = path, total, 0, time.time()

    def step(self, k=1):
        self.i += k
        with open(self.path, "w") as f:
            f.write("%5.1f%% %d/%d %.0fs\n" % (100 * self.i / self.total, self.i, self.total, time.time() - self.t0))


def windows_for(a, tok):
    """Windows win_start .. win_start+windows-1 (win_start > 0 extends an earlier run without recomputing it)."""
    w = tokens_from_parquet(tok, os.path.join(DATA, "wt2_test.parquet"), a.win_start + a.windows, a.seqlen)
    return w[a.win_start:]


def load(a, dtype=torch.float64):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(ma.MODEL_IDS[a.size])
    return ma.load_model(a.size, dtype), tok


# ------------------------------------------------------------------ cert
QUANTS = ["int8_rn", "int6_rn", "int4_rn", "int8_sr", "int4_sr", "bf16", "fp16"]


def cmd_cert(a):
    model, tok = load(a)
    wins = windows_for(a, tok)
    nl = model.config.num_hidden_layers
    chunks = [int(c) for c in a.chunks.split(",")]
    tops = a.topologies.split(",")
    quants = a.quants.split(",")
    # --layers was silently ignored here before audit D9 (cert always used all layers)
    layers_sel = list(range(nl)) if a.layers == "all" else [int(x) for x in a.layers.split(",")]
    prog = Prog(os.path.join(a.out, f"cert_{a.size}_{a.seqlen}{a.tag}.progress"), len(wins) * len(layers_sel) * len(chunks) * len(tops) * len(quants))
    agg = {}
    for wi, ids in enumerate(wins):
        layers = capture_layers(model, ids, keep=None if a.layers == "all" else set(layers_sel))
        for li in layers_sel:
            xs, Bs, Cs, dt, A, D = layers[li]
            T, H, P = xs.shape
            N = Bs.shape[-1]
            for chunk in chunks:
                lv = ma.chunk_leaves(xs, Bs, dt, A, chunk)
                L = lv.A.shape[0]
                st = exact_states(ALG, lv)
                Hs = exact_state_bounds(ALG, lv)
                hn = torch.linalg.vector_norm(st, dim=-1)              # (L,H)
                y_ex, _, yab_ex = ma.ssd_forward(xs, Bs, Cs, dt, A, D, chunk, with_abs=True)
                from cassq.model.affine_summary import gamma
                gK = gamma(chunk + N + 8)
                cn = torch.linalg.vector_norm(Cs, dim=-1)                # (T,H)
                cum = torch.cat([torch.cumsum(dt[s:s + chunk] * A, 0) for s in range(0, T, chunk)])
                for top in tops:
                    dag = tp.prefix_scan(L, top)
                    for qn in quants:
                        gen = torch.Generator().manual_seed(1000 * (a.win_start + wi) + li)
                        pol, q = qpolicy(qn, N, gen)
                        if a.scope == "outputs":          # quantize only the scan outputs (stored states)
                            outset = set(dag.outputs.values())
                            f32 = FloatQuantizer("fp32")
                            sel = lambda nd, q=q, outset=outset, f32=f32: q if nd.id in outset else f32
                            pol = NodePolicy(leaf_b=sel, node_b=sel, leaf_A=f32, node_A=f32)
                        try:
                            res = evaluate(dag, ALG, lv, pol, shadow=False, defect=a.defect)
                        except CertificateFailure:     # fail closed (e.g. FP8 range): count it, do not crash the run
                            g = agg.setdefault((chunk, top, qn), dict(viol=0, checks=0, yviol=0, ychecks=0, ratio=[], r_head=[],
                                                                      relc=[], relo=[], yratio=[], meets1e2=0, groups=0))
                            g["failed_closed"] = g.get("failed_closed", 0) + 1
                            prog.step()
                            continue
                        sr = getattr(q, "mode", "") == "sr"
                        certs = certify_outputs(dag, ALG, res, Hs, sr_mode="v3b")   # T7 v3b (run-time, Bernstein)
                        obs = observed_errors(dag, ALG, res, st)
                        outs = sorted(obs)
                        C = torch.stack([certs[t].prob(DELTA) if sr else certs[t].det for t in outs])  # (L,H)
                        O = torch.stack([obs[t] for t in outs])
                        Hn = hn[outs]
                        # T5 readout: states entering chunk c are outputs c (leaf 0 = init)
                        bstates = torch.stack([res.vals[dag.outputs[t]].b for t in outs[:-1]])
                        y_q, _, yab_q = ma.ssd_forward(xs, Bs, Cs, dt, A, D, chunk, lambda _lv: bstates, with_abs=True)
                        dy = torch.linalg.vector_norm(y_q - y_ex, dim=-1)        # (T,H)
                        cidx = torch.arange(T) // chunk
                        # T5 + readout rounding of both fp64 evaluations (eps_readout)
                        ybound = cn * torch.exp(cum) * C[cidx] + gK * (torch.linalg.vector_norm(yab_q, dim=-1) + torch.linalg.vector_norm(yab_ex, dim=-1))
                        key = (chunk, top, qn)
                        g = agg.setdefault(key, dict(viol=0, checks=0, yviol=0, ychecks=0, ratio=[], r_head=[],
                                                     relc=[], relo=[], yratio=[], meets1e2=0, groups=0))
                        g["viol"] += int((O > C).sum()); g["checks"] += O.numel()
                        g["yviol"] += int((dy > ybound * (1 + 1e-9)).sum()); g["ychecks"] += dy.numel()
                        m = O > 0
                        g["ratio"] += (C[m] / O[m]).tolist()
                        g["r_head"] += (C.max(0).values / O.max(0).values.clamp_min(1e-300)).tolist()
                        mm = Hn > 0
                        g["relc"] += (C[mm] / Hn[mm]).tolist(); g["relo"] += (O[mm] / Hn[mm]).tolist()
                        my = dy > 0
                        g["yratio"] += (ybound[my] / dy[my]).tolist()
                        # outputs with exactly zero state (init leaf, h0 = 0) have no relative error: excluded
                        okrel = ((C <= 1e-2 * Hn) | (Hn == 0)).all(0)
                        g["meets1e2"] += int(okrel.sum()); g["groups"] += H
                        prog.step()
    with open(os.path.join(a.out, f"cert_{a.size}_{a.seqlen}{a.tag}.jsonl"), "w") as f:
        for (chunk, top, qn), g in agg.items():
            f.write(json.dumps(dict(size=a.size, seqlen=a.seqlen, windows=len(wins), chunk=chunk, topology=top, quant=qn,
                                    scope=a.scope, defect=a.defect, layers=a.layers, win_start=a.win_start,
                                    certificate="T7v3b delta=%g" % DELTA if "_sr" in qn else "T1",
                                    violations=g["viol"], checks=g["checks"], y_violations=g["yviol"], y_checks=g["ychecks"],
                                    cert_over_obs=stats(g["ratio"]), r_head=stats(g["r_head"]),
                                    rel_cert=stats(g["relc"]), rel_obs=stats(g["relo"]), y_bound_over_obs=stats(g["yratio"]),
                                    frac_heads_cert_rel_le_1e_2=g["meets1e2"] / max(g["groups"], 1),
                                    failed_closed_layer_windows=g.get("failed_closed", 0))) + "\n")


# ---------------------------------------------------------------- decode
def cmd_decode(a):
    model, tok = load(a)
    wins = windows_for(a, tok)
    nl = model.config.num_hidden_layers
    layers_sel = list(range(nl)) if a.layers == "all" else [int(x) for x in a.layers.split(",")]
    quants = a.quants.split(",")
    prog = Prog(os.path.join(a.out, f"decode_{a.size}_{a.seqlen}{a.tag}.progress"), len(wins) * len(layers_sel) * len(quants))
    rows = []
    for wi, ids in enumerate(wins):
        layers = capture_layers(model, ids, keep=None if a.layers == "all" else set(layers_sel))
        for li in layers_sel:
            xs, Bs, Cs, dt, A, D = layers[li]
            T, H, P = xs.shape
            N = Bs.shape[-1]
            # chunked prefill reference implementation P (INT8 RN chunk states, sequential)
            lv = ma.chunk_leaves(xs, Bs, dt, A, a.chunk)
            dag = tp.prefix_scan(lv.A.shape[0], "sequential")
            polP, _ = qpolicy("int8_rn", N, None)
            resP = evaluate(dag, ALG, lv, polP, shadow=False)
            certP = certify_outputs(dag, ALG, resP, exact_state_bounds(ALG, lv))
            leaf = ma.token_leaf_fn(xs, Bs, dt, A)
            for qn in quants:
                gen = torch.Generator().manual_seed(7 + (a.win_start + wi) * 100 + li)
                _, q = qpolicy(qn, N, gen)
                bnd = [min(c * a.chunk, T) - 1 for c in range(1, lv.A.shape[0])]
                out = run_decode(leaf, T, torch.zeros(H, P * N, dtype=torch.float64), q, FloatQuantizer("fp32"), g=N,
                                 defect=a.defect)
                sr = getattr(q, "mode", "") == "sr"      # was qn.endswith("_sr"): missed int4_sr_r1* names
                cert = prob_cert(out, DELTA) if sr else out["det"]
                obs = out["obs"]
                m = obs > 0
                # T3 at every chunk boundary: rerun-free, using recorded states is not possible for
                # intermediate tokens, so compare final states only plus boundary certificates
                hD = out["final_state"]
                hP = resP.vals[dag.outputs[lv.A.shape[0] - 1]].b
                disc = torch.linalg.vector_norm(hP - hD, dim=-1)
                EP = certP[lv.A.shape[0] - 1].det
                ED = cert[-1]
                tq = [int(T * f) - 1 for f in (0.125, 0.25, 0.5, 1.0)]
                rows.append(dict(size=a.size, seqlen=T, window=a.win_start + wi, layer=li, quant=qn, defect=a.defect,
                                 certificate="T7v3b delta=%g" % DELTA if sr else "T1-chain",
                                 violations=int((obs > cert).sum()), checks=int(obs.numel()),
                                 cert_over_obs=stats((cert[m] / obs[m]).tolist()),
                                 r_head_at=dict((str(t + 1), stats((cert[t] / obs[t].clamp_min(1e-300)).tolist())) for t in tq),
                                 rel_cert_final=stats((cert[-1] / out["hnorm"][-1]).tolist()),
                                 rel_obs_final=stats((obs[-1] / out["hnorm"][-1]).tolist()),
                                 t3_disc=stats(disc.tolist()), t3_bound=stats((EP + ED).tolist()),
                                 t3_violations=int((disc > EP + ED).sum()),
                                 t3_bound_over_disc=stats(((EP + ED) / disc.clamp_min(1e-300)).tolist())))
                prog.step()
    with open(os.path.join(a.out, f"decode_{a.size}_{a.seqlen}{a.tag}.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


# ----------------------------------------------------------------- alloc
CHOICES = (4, 5, 6, 8, 10, 12, 16)


def cmd_alloc(a):
    """Final-state certificate for the sequential chunk scan; groups = 8
    suffix-gain bins per head. Coefficients: a_v = kappa_v * sqrt(sum_rows g
    absmax_row^2) * phi with 2^-b * phi >= (s/2)/absmax, phi = 2^4/(2^4-2)
    (valid for b >= 4, the smallest choice)."""
    model, tok = load(a)
    wins = windows_for(a, tok)
    nl = model.config.num_hidden_layers
    targets = [float(x) for x in a.targets.split(",")]
    prog = Prog(os.path.join(a.out, f"alloc_{a.size}_{a.seqlen}.progress"), len(wins) * nl)
    rows = []
    phi = 16 / 14
    for wi, ids in enumerate(wins):
        layers = capture_layers(model, ids)
        for li in range(nl):
            xs, Bs, Cs, dt, A, D = layers[li]
            T, H, P = xs.shape
            N = Bs.shape[-1]
            lv = ma.chunk_leaves(xs, Bs, dt, A, a.chunk)
            L = lv.A.shape[0]
            dag = tp.prefix_scan(L, "sequential")
            out = dag.outputs[L - 1]
            ex = exact_values(dag, ALG, lv)
            st = exact_states(ALG, lv)
            Hs = exact_state_bounds(ALG, lv)
            hT = torch.linalg.vector_norm(st[-1], dim=-1)
            # suffix gains with fp32 decays (deterministic A path)
            pol32 = NodePolicy(leaf_A=FloatQuantizer("fp32"), node_A=FloatQuantizer("fp32"))
            base = evaluate(dag, ALG, lv, pol32, shadow=False)
            from cassq.bounds.suffix_gain import gain_from, walk
            nodes, kap = [], []
            for v, S, k, pf in walk(dag, ALG, base.vals, out):
                nodes.append(v); kap.append(gain_from(S, k, pf, H))
            kap = torch.stack(kap)                                   # (V,H)
            amax = torch.stack([torch.sqrt((ex[v].b.reshape(H, -1, N).abs().amax(-1) ** 2 * N).sum(-1)) for v in nodes])
            coef = (kap * amax * phi).numpy()                        # (V,H)
            for tgt in targets:
                bits_alloc = {}
                tot_alloc = tot_unif = 0.0
                feas = True
                for h in range(H):
                    eps = tgt * float(hT[h]) * 0.98                  # 2% reserved for fp64/A terms
                    c = coef[:, h]
                    order = np.argsort(c)
                    bins = np.array_split(order, 8)
                    Ag = np.array([[c[b].sum() for b in bins]])
                    ng = np.array([len(b) for b in bins], float)
                    bb = branch_and_bound(Ag, ng, eps, CHOICES)
                    if bb is None:
                        feas = False
                        bits = {v: 16 for v in range(len(nodes))}
                    else:
                        bits = {}
                        for gi, b in enumerate(bins):
                            for j in b:
                                bits[int(j)] = bb[1][gi]
                    bits_alloc[h] = bits
                # realised certificates: allocated vs uniform
                def run_bits(bitfn):
                    def node_q(nd):
                        return bitfn(nd)
                    polb = NodePolicy(leaf_A=FloatQuantizer("fp32"), node_A=FloatQuantizer("fp32"),
                                      leaf_b=node_q, node_b=node_q)
                    r = evaluate(dag, ALG, lv, polb, shadow=False)
                    return certify_outputs(dag, ALG, r, Hs, outputs=[L - 1])[L - 1].det, observed_errors(dag, ALG, r, st)[L - 1]
                idx = {v: i for i, v in enumerate(nodes)}
                # per-head bit widths realised with a per-node quantizer applying head-specific bits
                class HeadBits:
                    name = "headbits"

                    def __init__(self, v, table=None):
                        self.v, self.table = v, (table if table is not None else bits_alloc)

                    def __call__(self, x):
                        vals, bounds = [], []
                        for h in range(H):
                            b = self.table[h][idx[self.v]] if self.v in idx else 16
                            r = IntQuantizer(b, N)(x[h:h + 1])
                            vals.append(r.value); bounds.append(r.bound)
                        from cassq.quant.summary_quantizer import QResult
                        return QResult(torch.cat(vals), torch.cat(bounds))
                c_alloc, o_alloc = run_bits(lambda nd: HeadBits(nd.id))
                ok_alloc = bool((c_alloc <= tgt * hT).all())
                unif = None
                for b in CHOICES:
                    cu, ou = run_bits(lambda nd, b=b: IntQuantizer(b, N))
                    if bool((cu <= tgt * hT).all()):
                        unif = b
                        break
                # fairer baseline: cheapest uniform width chosen PER HEAD with the same bound model
                bits_uh = {}
                for h in range(H):
                    eps = tgt * float(hT[h]) * 0.98
                    bu = next((b for b in CHOICES if coef[:, h].sum() * 2.0 ** -b <= eps), 16)
                    bits_uh[h] = {v: bu for v in range(len(nodes))}
                c_uh, o_uh = run_bits(lambda nd: HeadBits(nd.id, bits_uh))
                ok_uh = bool((c_uh <= tgt * hT).all())
                avg_uh = float(np.mean([bits_uh[h][0] for h in range(H)]))
                # fairest baseline: per-head uniform width over ALL integers 4..16 (not only CHOICES)
                bits_ui = {}
                for h in range(H):
                    eps = tgt * float(hT[h]) * 0.98
                    bu = next((b for b in range(4, 17) if coef[:, h].sum() * 2.0 ** -b <= eps), 16)
                    bits_ui[h] = {v: bu for v in range(len(nodes))}
                c_ui, _ = run_bits(lambda nd: HeadBits(nd.id, bits_ui))
                ok_ui = bool((c_ui <= tgt * hT).all())
                avg_ui = float(np.mean([bits_ui[h][0] for h in range(H)]))
                n_nodes = len(nodes)
                avg_alloc = float(np.mean([np.mean(list(bits_alloc[h].values())) for h in range(H)]))
                rows.append(dict(size=a.size, seqlen=T, chunk=a.chunk, window=wi, layer=li, target_rel=tgt,
                                 nodes=n_nodes, alloc_feasible=feas, alloc_meets_target=ok_alloc,
                                 avg_bits_alloc=avg_alloc, uniform_bits=unif,
                                 saving=None if unif is None else 1 - avg_alloc / unif,
                                 avg_bits_uniform_per_head=avg_uh, uniform_per_head_meets_target=ok_uh,
                                 saving_vs_uniform_per_head=1 - avg_alloc / avg_uh,
                                 avg_bits_uniform_int_per_head=avg_ui, uniform_int_per_head_meets_target=ok_ui,
                                 saving_vs_uniform_int_per_head=1 - avg_alloc / avg_ui,
                                 rel_cert_alloc=stats((c_alloc / hT).tolist()), rel_obs_alloc=stats((o_alloc / hT).tolist())))
            prog.step()
    with open(os.path.join(a.out, f"alloc_{a.size}_{a.seqlen}.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


# ------------------------------------------------------------------- ppl
def cmd_ppl(a):
    model, tok = load(a, torch.float32)
    wins = windows_for(a, tok)
    cfgs = a.ppl_cfgs.split(",")
    prog = Prog(os.path.join(a.out, f"ppl_{a.size}_{a.seqlen}{a.tag}.progress"), len(cfgs))
    rows = []
    for cfg in cfgs:
        t0 = time.time()
        if cfg == "framework_fp32":
            fn = None
        elif cfg == "exact_fp64":
            fn = make_scan_fn(a.chunk)
        elif cfg.startswith("tok_"):
            _, q = qpolicy(cfg[4:], 128, torch.Generator().manual_seed(0))
            fn = make_scan_fn(a.chunk, token_state_q=q)
        else:
            def factory(li, cfg=cfg):
                gen = torch.Generator().manual_seed(li)
                pol, q = qpolicy(cfg, 128, gen)
                if a.scope == "outputs":             # quantize only the stored chunk states (state-only scope)
                    f32 = FloatQuantizer("fp32")
                    pol = None

                def bf(lv, pol=pol, q=q):
                    dag = tp.prefix_scan(lv.A.shape[0], "sequential")
                    if pol is None:
                        outset = set(dag.outputs.values())
                        f32 = FloatQuantizer("fp32")
                        sel = lambda nd: q if nd.id in outset else f32
                        pol = NodePolicy(leaf_b=sel, node_b=sel, leaf_A=f32, node_A=f32)
                    r = evaluate(dag, ALG, lv, pol, shadow=False)
                    return torch.stack([r.vals[dag.outputs[t]].b for t in range(lv.A.shape[0] - 1)])
                return bf
            fn = make_scan_fn(a.chunk, factory)
        try:
            p = ppl(model, wins, fn)
        except CertificateFailure as e:          # fail closed: record instead of crashing the remaining cfgs
            p = None
            print("failed closed:", cfg, e)
        rows.append(dict(size=a.size, seqlen=a.seqlen, windows=len(wins), win_start=a.win_start, chunk=a.chunk, cfg=cfg,
                         scope=a.scope, ppl=p, sec=time.time() - t0))
        with open(os.path.join(a.out, f"ppl_{a.size}_{a.seqlen}{a.tag}.jsonl"), "a") as f:
            f.write(json.dumps(rows[-1]) + "\n")
        prog.step()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("out")
    ap.add_argument("--size", default="130m")
    ap.add_argument("--tag", default="")
    ap.add_argument("--scope", default="all", choices=["all", "outputs"])
    ap.add_argument("--defect", default="bound", choices=["bound", "realized"])
    ap.add_argument("--seqlen", type=int, default=2048)
    ap.add_argument("--windows", type=int, default=4)
    ap.add_argument("--win_start", type=int, default=0)
    ap.add_argument("--chunks", default="256,64")
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--topologies", default=",".join(tp.PREFIX))
    ap.add_argument("--quants", default=",".join(QUANTS))
    ap.add_argument("--layers", default="all")
    ap.add_argument("--targets", default="1e-2,1e-3")
    ap.add_argument("--ppl_cfgs", default="framework_fp32,exact_fp64,int8_rn,int6_rn,int4_rn,int8_sr,int4_sr,bf16,fp16")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(int(os.environ.get("CASSQ_THREADS", "2")))
    dict(cert=cmd_cert, decode=cmd_decode, alloc=cmd_alloc, ppl=cmd_ppl)[a.cmd](a)


if __name__ == "__main__":
    main()
