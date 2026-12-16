"""Deterministic caps on node errors and on stochastic-rounding defects.

Used by the T7 concentration certificate, which needs a *deterministic*
(not random) cap c_v >= ||SR defect of v|| for every SR node.

Per row (rows of size g of the b coefficient), the pre-quantization error of
a compose node satisfies (exact identity + triangle inequality)

  x_v - b_v = A^_R (b^_L - b_L) + (A^_R - A_R) b_L + (b^_R - b_R) + fl-error

so  D_pre <= |A^_R| D_L + |A^_R - A_R| ||b_L|| + D_R + gamma_2(|A^_R|(||b_L||+D_L)
             + ||b_R|| + D_R)             (scalar-decay algebra, row-wise)

and the row absmax of x_v is at most absmax(b_v) + D_pre, which caps the
scale and hence the quantizer defect. A^ is deterministic because A is only
ever rounded deterministically (asserted by the caller). The caps use exact
node values, so they are a shadow-mode (offline) quantity; see PROOF_LEDGER
T7 for the scope statement.
"""
import torch

from ..model.affine_summary import gamma
from ..quant.scales import FORMATS
from ..quant.summary_quantizer import FloatQuantizer, Identity, IntQuantizer


def _rows(b, g):
    H, d = b.shape
    return b.reshape(H, d // g, g)


def _noise_rows(q, rowcap, g):
    """Per-row cap on the quantizer defect given per-row absmax caps."""
    if isinstance(q, Identity):
        return torch.zeros_like(rowcap)
    if isinstance(q, IntQuantizer):
        step = 0.5 if q.mode == "rn" else 1.0
        s = rowcap / (2 ** (q.bits - 1) - 1) * (1 + 2.0 ** -23)
        return step * s * g ** 0.5
    if isinstance(q, FloatQuantizer):
        u, eta = FORMATS[q.fmt]["u"], FORMATS[q.fmt]["eta"]
        return u * rowcap * g ** 0.5 + eta * g ** 0.5
    raise TypeError(type(q))


def sr_caps(dag, alg, res, exact_vals, policy, g, delta_caps=1e-6):
    """Return ({node_id: c_v (H,)} for SR nodes, {node_id: row error caps}).

    Version 2 (probabilistic caps, stopped-martingale construction, see
    PROOF_LEDGER T7). Each node's row error is split into a deterministic part
    Ddet (A-defects, fp64 rounding, RN/float quantizers) and a random part with
    variance proxy V (sum of squared suffix-weighted SR caps). The scale cap of
    an SR node uses Ddet + z sqrt(V) for its children, z = sqrt(2 ln(2/d'')),
    d'' = delta_caps / (#nodes * #rows); with probability >= 1 - delta_caps all
    these row bounds hold simultaneously (union bound; Pinelis on the stopped
    process), and on that event every SR defect is below its cap. The final
    T7 statement therefore fails with probability <= delta + delta_caps.

    Version 1 used worst-case child errors; its caps grow geometrically along a
    chain (factor ~ 1 + sqrt(g)/qmax per node) and are useless for long chains
    at low bit-width (counterexample CE-02).
    """
    import math
    H = exact_vals[0].b.shape[0]
    matrix = exact_vals[0].A.dim() == 3
    g_ = exact_vals[0].b.shape[-1] if matrix else g
    R = exact_vals[0].b.shape[-1] // g_
    z = math.sqrt(2 * math.log(2 * len(dag.nodes) * R / delta_caps))
    Dd, V, caps, Dp = {}, {}, {}, {}
    for nd in dag.nodes:
        rows_ex = _rows(exact_vals[nd.id].b, g_)
        zero = torch.zeros(rows_ex.shape[:2], dtype=torch.float64)
        if nd.is_leaf:
            dd, vv = zero, zero
            q = policy.get("leaf_b", nd)
        else:
            L, Rt = nd.left, nd.right
            AR, ARex = res.vals[Rt].A, exact_vals[Rt].A
            bL = torch.linalg.vector_norm(_rows(exact_vals[L].b, g_), dim=-1)
            bR = torch.linalg.vector_norm(_rows(exact_vals[Rt].b, g_), dim=-1)
            nA = alg.a_norm(AR)[:, None]
            dA = alg.a_norm(AR - ARex)[:, None]
            if matrix:
                n = AR.shape[-1]
                fp = gamma(n + 1) * (torch.linalg.matrix_norm(AR, ord="fro")[:, None] * (bL + Dp[L]) + bR + Dp[Rt])
            else:
                fp = gamma(2) * (nA * (bL + Dp[L]) + bR + Dp[Rt])
            dd = nA * Dd[L] + dA * bL + Dd[Rt] + fp
            vv = nA ** 2 * V[L] + V[Rt]
            q = policy.get("node_b", nd)
        pre = dd + z * torch.sqrt(vv)
        rowcap = rows_ex.abs().amax(-1) + pre
        nr = _noise_rows(q, rowcap, g_) * (1 + 1e-12)
        if getattr(q, "mode", None) == "sr":
            caps[nd.id] = torch.sqrt((nr ** 2).sum(-1))
            vv = vv + nr ** 2
        else:
            dd = dd + nr
        Dd[nd.id], V[nd.id] = dd * (1 + 1e-12), vv
        Dp[nd.id] = Dd[nd.id] + z * torch.sqrt(vv)
    return caps, Dp
