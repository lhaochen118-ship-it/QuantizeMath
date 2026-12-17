"""Evaluate a scan DAG with a quantization policy (shadow mode).

For every node v the implemented summary is
    leaf:    hat F_v = Q(F_v)
    compose: hat F_v = Q(fl(hat F_R o hat F_L))
and we record certified bounds on the local affine defect
    R_v = hat F_v - (hat F_R o hat F_L)   (exact composition of the
computed children), split into the quantizer part and the fp64
composition-rounding part. Actual defects are also stored (shadow mode)
for the exact-decomposition check.
"""
from dataclasses import dataclass, field
from typing import List

import torch

from ..model.affine_summary import Summary
from ..quant.summary_quantizer import NodePolicy


@dataclass
class NodeRecord:
    EA_bound: torch.Tensor      # (H,) bound on ||E_v||_2 (quant + fp64)
    eb_det: torch.Tensor        # (H,) deterministic part of ||e_v|| bound
    eb_sr: torch.Tensor         # (H,) SR-quantizer part (0 if RN)
    stochastic: bool
    EA_act: torch.Tensor = None # actual matrix defect (shadow)
    eb_act: torch.Tensor = None # actual vector defect (shadow)
    sr_var: torch.Tensor = None # (H,) predictable SR variance (T7 v3 Bernstein)
    sr_max: torch.Tensor = None # (H,) predictable SR entrywise range


@dataclass
class EvalResult:
    vals: List[Summary]
    recs: List[NodeRecord] = field(default_factory=list)


def leaf_summary(leaves: Summary, i: int) -> Summary:
    return Summary(leaves.A[i], leaves.b[i])


def sr_bias_of(rb, x):
    """Deterministic part of an SR defect: the quantizer's own bound if it gives one,
    else u||x|| (legacy; every SR quantizer in cassq.quant now sets sr_bias)."""
    if getattr(rb, "sr_bias", None) is not None:
        return rb.sr_bias
    return (2.0 ** -53) * (1 + 1e-12) * torch.linalg.vector_norm(x.reshape(x.shape[0], -1), dim=-1)


def evaluate(dag, alg, leaves: Summary, policy: NodePolicy = None,
             shadow: bool = True, defect: str = "bound") -> EvalResult:
    """defect="realized": the deterministic local defect of RN/float
    quantizers is the certified bound on the ACTUAL ||q(x) - x|| (known at
    run time, when x is quantized) instead of the worst case s/2 per entry."""
    policy = policy or NodePolicy()
    vals, recs = [], []
    for nd in dag.nodes:
        if nd.is_leaf:
            base = leaf_summary(leaves, nd.l)
            H = base.A.shape[0]
            fpA = torch.zeros(H, dtype=torch.float64)
            fpb = torch.zeros(H, dtype=torch.float64)
            qa, qb = policy.get("leaf_A", nd), policy.get("leaf_b", nd)
        else:
            L, R = vals[nd.left], vals[nd.right]
            base = alg.compose(L, R)
            fpA, fpb = alg.compose_fp_bound(L, R)
            qa, qb = policy.get("node_A", nd), policy.get("node_b", nd)
        ra, rb = qa(base.A), qb(base.b)
        v = Summary(ra.value, rb.value)
        vals.append(v)
        rec = NodeRecord(
            EA_bound=(ra.realized if (defect == "realized" and ra.realized is not None) else ra.bound) + fpA,
            # SR: E[q(x)|past] = fl(x/s) s; deterministic bias <= u ||x|| (kept in eb_det)
            eb_det=fpb + (sr_bias_of(rb, base.b)
                          if rb.stochastic else
                          (rb.realized if (defect == "realized" and rb.realized is not None) else rb.bound)),
            eb_sr=rb.bound if rb.stochastic else torch.zeros_like(rb.bound),
            stochastic=rb.stochastic,
            sr_var=rb.sr_var, sr_max=rb.sr_max,
        )
        if shadow:
            rec.EA_act = v.A - base.A
            rec.eb_act = v.b - base.b
        recs.append(rec)
    return EvalResult(vals, recs)


def exact_values(dag, alg, leaves: Summary) -> List[Summary]:
    return evaluate(dag, alg, leaves, NodePolicy(), shadow=False).vals
