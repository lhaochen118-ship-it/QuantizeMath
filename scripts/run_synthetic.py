"""Wave 1 synthetic falsification sweep (CPU, fp64 reference).

For every (family, topology, quantizer, T, seed) evaluates the quantized scan,
the T1 deterministic certificate (RN / float quantizers) or the T7 SR
certificate (delta per output), the naive kappa=1 bound, and the T2 bound, and
writes one JSON line per configuration with the full ratio distribution
summary. A violation of any deterministic certificate is a FAIL and is
written to research/cassq/counterexamples/.

usage: python scripts/run_synthetic.py OUT.jsonl [--quick | --a4]
--a4: NEXT_RUNS A4 (open item O1). Deterministic configs on all-prefix DAGs
      (matrix + scalar families) also get the H_mode="best" certificate
      (a posteriori ||h^|| + cert instead of the a priori norm-product H),
      reported as cert_over_obs_best / best_over_apriori.
"""
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch

from cassq.bounds.certificate import certify_outputs, observed_errors, t2_bound
from cassq.bounds.local_defect import sr_caps
from cassq.bounds.state_bounds import exact_state_bounds, exact_states
from cassq.model.affine_summary import MatrixAlgebra, ScalarDecayAlgebra
from cassq.model.recurrence_spec import MATRIX_FAMILIES, SCALAR_FAMILIES, matrix_family, scalar_family
from cassq.quant.summary_quantizer import FloatQuantizer, IntQuantizer, NodePolicy
from cassq.runtime.prefill import evaluate, exact_values
from cassq.scan import topology as tp

DELTA = 1e-6
TOPS = list(tp.PREFIX) + ["reduce_left", "reduce_right", "reduce_balanced", "reduce_random"]


def quantizers(name, g, gen):
    if name.startswith("int"):
        bits, mode = int(name[3:-3]), name[-2:]
        q = IntQuantizer(bits, g, mode, generator=gen)
        return NodePolicy(leaf_b=q, node_b=q, leaf_A=FloatQuantizer("fp32"), node_A=FloatQuantizer("fp32"))
    q = FloatQuantizer(name)
    return NodePolicy(leaf_b=q, node_b=q, leaf_A=q, node_A=q)


def stats(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return None
    return dict(min=float(x.min()), p10=float(np.percentile(x, 10)), median=float(np.median(x)),
                p90=float(np.percentile(x, 90)), max=float(x.max()))


def one(alg_name, fam, top, qname, T, seed, H=4, d=128, g=32):
    if alg_name == "scalar":
        alg, lv = ScalarDecayAlgebra(), scalar_family(fam, T, H, d, seed=seed)
    else:
        alg, lv = MatrixAlgebra(), matrix_family(fam, T, H, 6, seed=seed)
        g = 6
    L = lv.A.shape[0]
    dag = tp.build(L, top, seed=seed) if top.startswith("reduce_") else tp.build(L, top)
    gen = torch.Generator().manual_seed(seed)
    pol = quantizers(qname, g, gen)
    res = evaluate(dag, alg, lv, pol, shadow=False, defect=os.environ.get("CASSQ_DEFECT", "bound"))
    st = exact_states(alg, lv)
    Hs = exact_state_bounds(alg, lv)
    sr = qname.endswith("_sr")
    srm = os.environ.get("CASSQ_SR", "v3")
    caps = sr_caps(dag, alg, res, exact_values(dag, alg, lv), pol, g)[0] if (sr and srm == "v2") else None
    certs = certify_outputs(dag, alg, res, Hs, sr_caps=caps, sr_mode=srm)
    naive = certify_outputs(dag, alg, res, Hs, sr_caps=caps, naive=True, sr_mode=srm)
    obs = observed_errors(dag, alg, res, st)
    srdet = certify_outputs(dag, alg, res, Hs) if sr else None   # SR treated deterministically (sum of |terms|)
    best = None
    if not sr and top in tp.PREFIX:                               # A4: a posteriori incoming-state bound
        best = certify_outputs(dag, alg, res, Hs, H_mode="best", sr_mode="det")
    brat, bviol, b_over_a = [], 0, []
    rat, nrat, drat, viol, tot = [], [], [], 0, 0
    for t in obs:
        c = certs[t].prob(DELTA) if sr else certs[t].det
        cn = naive[t].prob(DELTA) if sr else naive[t].det
        o = obs[t]
        viol += int((o > c).sum()); tot += o.numel()
        ok = o > 0
        rat += (c[ok] / o[ok]).tolist(); nrat += (cn[ok] / c[ok]).tolist()
        if sr:
            drat += (srdet[t].det[ok] / c[ok]).tolist()
        if best is not None:
            cb = best[t].det
            bviol += int((o > cb).sum())
            brat += (cb[ok] / o[ok]).tolist(); b_over_a += (cb[ok] / c[ok]).tolist()
    last = max(dag.outputs)
    t2, depth = t2_bound(dag, alg, res, Hs, dag.outputs[last])
    c_last = certs[last].prob(DELTA) if sr else certs[last].det
    st_norm = float(torch.linalg.vector_norm(st[last], dim=-1).mean())
    return dict(alg=alg_name, family=fam, topology=top, quant=qname, T=T, seed=seed, H=H,
                n_outputs=len(obs), n_checks=tot, violations=viol,
                cert_over_obs=stats(rat), naive_over_cert=stats(nrat),
                srdet_over_cert=stats(drat) if sr else None,
                t2_over_t1_last=float((t2 / c_last).max()), depth_last=depth,
                rel_cert_last=float((c_last / st_norm).max()),
                rel_obs_last=float((obs[last] / st_norm).max()),
                violations_best=bviol if best is not None else None,
                cert_over_obs_best=stats(brat) if best is not None else None,
                best_over_apriori=stats(b_over_a) if best is not None else None,
                certificate=("T7%s delta=%g" % (os.environ.get("CASSQ_SR", "v3"), DELTA)) if sr else "T1 deterministic")


def main():
    out = sys.argv[1]
    quick = "--quick" in sys.argv
    grid = []
    if "--a4" in sys.argv:
        for seed in (0, 1, 2):
            for fam in MATRIX_FAMILIES:
                for top in tp.PREFIX:
                    for q in ("bf16", "fp16"):
                        grid.append(("matrix", fam, top, q, 64, seed))
            for fam in SCALAR_FAMILIES:
                for top in tp.PREFIX:
                    for q in ("int4_rn", "int8_rn", "bf16"):
                        grid.append(("scalar", fam, top, q, 256, seed))
        quick = None
    Ts = [] if quick is None else ([64] if quick else [64, 256])
    for T in Ts:
        for fam in SCALAR_FAMILIES:
            for top in TOPS:
                for q in ("int4_rn", "int8_rn", "int4_sr", "int8_sr", "bf16"):
                    grid.append(("scalar", fam, top, q, T, 0))
        for fam in MATRIX_FAMILIES:
            for top in TOPS:
                for q in ("bf16", "fp16"):
                    grid.append(("matrix", fam, top, q, min(T, 64), 0))
    for seed in ((1, 2) if quick is not None else ()):           # extra seeds on a core subset
        for top in TOPS:
            for q in ("int4_rn", "int4_sr"):
                grid.append(("scalar", "random", top, q, 64, seed))
    t0 = time.time()
    fails = []
    with open(out, "w") as f:
        for i, cfg in enumerate(grid):
            try:
                r = one(*cfg)
            except Exception as e:      # fail closed: record, never hide
                r = dict(zip(("alg", "family", "topology", "quant", "T", "seed"), cfg), error=repr(e))
            f.write(json.dumps(r) + "\n"); f.flush()
            if r.get("violations"):
                fails.append(r)
            pct = 100 * (i + 1) / len(grid)
            with open(out + ".progress", "w") as p:
                p.write("%5.1f%% %d/%d %.0fs\n" % (pct, i + 1, len(grid), time.time() - t0))
    print("configs", len(grid), "violations", sum(r["violations"] for r in fails))
    if fails:
        d = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "research/cassq/counterexamples")
        with open(os.path.join(d, "synthetic_violations.jsonl"), "a") as f:
            for r in fails:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
