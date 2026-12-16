"""Certificates for every output of a scan DAG.

T1 (exact decomposition, shadow check):
    hat h_t - h_t = sum_{v in tree(t)} S_v (E_v h_{l_v-1} + e_v)
T1 corollary (deterministic certificate, run-time quantities only):
    ||hat h_t - h_t|| <= sum_v kappa_v (||E_v|| H_v + ||e_v||)
T2 (depth-bounded):  eps_bar (D+1) sum_r kappa_bar_r
T7 (SR concentration, new; see PROOF_LEDGER): with b-quantization by
    stochastic rounding and deterministic A rounding,
    P( ||hat h_t - h_t|| > Det_t + sqrt(2 ln(2/delta)) * B_t ) <= delta,
    B_t^2 = sum_{v SR} kappa_v^2 c_v^2, c_v a deterministic cap on the SR
    defect of v (from ``sr_caps``). Pinelis (1994), Thm 3.5, Hilbert space.

Every certificate is inflated by SAFETY = 1 + 1e-9 to absorb the fp64
rounding of the certificate arithmetic itself (sums of < 1e6 nonnegative
terms, each a product of <= 4 factors: relative error <= gamma_{1e6+4}
~ 1.1e-10 < 1e-9; the term count is asserted).
"""
import math
from dataclasses import dataclass

import torch

from .state_bounds import incoming_bound
from .suffix_gain import gain_from, suffix_gain, suffix_operator, walk

SAFETY = 1 + 1e-9


K_GRID = 2200            # lambda grid 2^k, k = -1100..1099 (union bound over K values)
K_LO = -1100


def realized_dev(V, M, delta, K=K_GRID, k_lo=K_LO):
    """T7 v3 (realized-variance, run-time computable) deviation bound.

    For a Hilbert-space martingale f_n = sum_j d_j with ||d_j|| <= c_j, c_j
    PREDICTABLE (known before the SR draw of step j), and for any fixed
    lambda > 0, the process cosh(lambda ||f_n||) * exp(-sum_{j<=n} psi(lambda c_j)),
    psi(y) = e^y - 1 - y, is a positive supermartingale (Pinelis 1994, step
    inequality in the proof of Thm 3.2, D = 1). Ville + cosh(x) >= e^x / 2 give,
    with probability >= 1 - delta/K,
        ||f_n|| < (sum_j psi(lambda c_j) + ln(2K/delta)) / lambda   for all n.
    With psi(y) <= y^2 e^y / 2, V = sum c_j^2 and M = max c_j:
        ||f_n|| < (lambda^2 V e^{lambda M} / 2 + ln(2K/delta)) / lambda.
    Union over the deterministic grid lambda_k = 2^k; we evaluate the grid
    points near the Gaussian optimum (a minimum over a subset is still valid).
    Total failure probability <= delta. No caps and no exact values needed.
    """
    V = torch.as_tensor(V, dtype=torch.float64)
    M = torch.as_tensor(M, dtype=torch.float64)
    L = math.log(2 * K / delta)
    out = torch.zeros_like(V)
    pos = V > 0
    if not bool(pos.any()):
        return out
    Vp, Mp = V[pos], M[pos]
    kstar = torch.round(0.5 * torch.log2(2 * L / Vp))
    best = torch.full_like(Vp, float("inf"))
    for off in range(-6, 7):
        k = (kstar + off).clamp(k_lo, k_lo + K - 1)
        lam = torch.pow(2.0, k)
        val = (lam ** 2 * Vp * torch.exp(torch.clamp(lam * Mp, max=700.0)) / 2 + L) / lam
        val = torch.where(lam * Mp > 700.0, torch.full_like(val, float("inf")), val)
        best = torch.minimum(best, val)
    out[pos] = best
    return out


@dataclass
class OutputCertificate:
    t: int
    det: torch.Tensor          # (H,) deterministic certificate
    sr_dev: torch.Tensor       # (H,) sqrt(V): root-sum-square of (weighted) SR increment bounds
    n_nodes: int
    depth_terms: int
    sr_max: torch.Tensor = None  # (H,) M: max weighted SR increment bound (T7 v3 only)

    def prob(self, delta: float) -> torch.Tensor:
        if self.sr_max is not None:      # T7 v3, realized variance
            return self.det + realized_dev(self.sr_dev ** 2, self.sr_max, delta)
        return self.det + math.sqrt(2 * math.log(2 / delta)) * self.sr_dev


def certify_outputs(dag, alg, res, Hs, sr_caps=None, outputs=None,
                    naive=False, H_mode="apriori", sr_mode="det"):
    """Return {t: OutputCertificate}. ``naive=True`` drops suffix weighting
    (kappa := 1), the 'naive sum of errors' ablation (valid only when every
    suffix product has norm <= 1).

    SR nodes: sr_caps given -> T7 v2 (shadow caps); sr_mode="v3" -> T7 v3
    (realized variance from the actual, predictable SR increment bounds
    kappa_v * eb_sr_v; see realized_dev); otherwise SR defects are treated
    deterministically (always valid). sr_mode="v3b": Bernstein form, each SR
    entry is its own martingale step with predictable variance p(1-p)s^2 and
    range s*max(p,1-p) (Bennett: E psi(lam|d|) <= sigma^2 psi(lam m)/m^2), so V
    is the predictable variance sum and M the max weighted entry range.

    H_mode="best" (deterministic certificates on all-prefix DAGs only): the
    incoming-state bound of a node starting at l is
    min(H_apriori[l-1], ||hat h_{l-1}|| + cert_{l-1}), both valid; outputs are
    processed in increasing t so cert_{l-1} is available (a posteriori bound
    from the implemented prefix state)."""
    certs = {}
    H = Hs.shape[1]
    outs = dag.outputs if outputs is None else {t: dag.outputs[t] for t in outputs}
    Hcur = Hs
    if H_mode == "best":
        if sr_caps is not None or sr_mode in ("v3", "v3b") or set(dag.outputs) != set(range(dag.n_leaves)) or outputs is not None:
            raise ValueError("H_mode='best' needs deterministic certificates on an all-prefix DAG")
        Hcur = Hs.clone()
        outs = dict(sorted(outs.items()))
    for t, out in outs.items():
        det = torch.zeros(H, dtype=torch.float64)
        var = torch.zeros(H, dtype=torch.float64)
        mx = torch.zeros(H, dtype=torch.float64)
        n = 0
        for v, S, k, pf in walk(dag, alg, res.vals, out):
            n += 1
            rec = res.recs[v]
            kap = torch.ones(H, dtype=torch.float64) if naive else gain_from(S, k, pf, H)
            Hin = incoming_bound(Hcur, dag.nodes[v].l)
            det = det + kap * (rec.EA_bound * Hin + rec.eb_det)
            if rec.stochastic:
                if sr_caps is not None:
                    var = var + (kap * sr_caps[v]) ** 2
                elif sr_mode == "v3":          # Azuma form: increment = whole node defect
                    c = kap * rec.eb_sr
                    var = var + c ** 2
                    mx = torch.maximum(mx, c)
                elif sr_mode == "v3b":         # Bernstein form: per-entry steps, predictable variance
                    var = var + kap ** 2 * rec.sr_var
                    mx = torch.maximum(mx, kap * rec.sr_max)
                else:
                    det = det + kap * rec.eb_sr
        assert n < 10 ** 6
        v3 = sr_caps is None and sr_mode in ("v3", "v3b")
        certs[t] = OutputCertificate(t, det * SAFETY, torch.sqrt(var) * SAFETY, n, 0,
                                     mx * SAFETY if v3 else None)
        if H_mode == "best":
            hhat = alg.b_norm(alg.apply(res.vals[out], torch.zeros_like(res.vals[out].b)))
            Hcur[t] = torch.minimum(Hs[t], (hhat + certs[t].det) * (1 + 4 * 2.0 ** -53))
    return certs


def decomposition_terms(dag, alg, res, states, out):
    """Exact T1 sum with actual defects (shadow mode). ``states[k]`` is the
    fp64 reference state after leaf k."""
    total = torch.zeros_like(res.vals[out].b)
    for v, S, k, pf in walk(dag, alg, res.vals, out):
        rec = res.recs[v]
        l = dag.nodes[v].l
        h_in = torch.zeros_like(total) if l == 0 else states[l - 1]
        term = alg.a_apply(rec.EA_act, h_in) + rec.eb_act
        if S is not None:
            term = alg.a_apply(S, term)
        total = total + term
    return total


def observed_errors(dag, alg, res, states):
    """||hat h_t - h_t|| per output, computing hat h_t = apply(hat F_out, 0)."""
    out = {}
    for t, nid in dag.outputs.items():
        v = res.vals[nid]
        hhat = alg.apply(v, torch.zeros_like(v.b))
        out[t] = alg.b_norm(hhat - states[t])
    return out


# ---------------------------------------------------------------- T2
def t2_bound(dag, alg, res, Hs, out):
    """eps_bar (D+1) sum_r kappa_bar_r, kappa_bar_r = max kappa over nodes of
    the output tree ending at r. Returns (bound, depth)."""
    H = Hs.shape[1]
    eps_bar = torch.zeros(H, dtype=torch.float64)
    kbar = {}
    for v, sibs in dag.unfold(out):
        rec = res.recs[v]
        Hin = incoming_bound(Hs, dag.nodes[v].l)
        eps = rec.EA_bound * Hin + rec.eb_det + rec.eb_sr
        eps_bar = torch.maximum(eps_bar, eps)
        r = dag.nodes[v].r
        k = suffix_gain(alg, res.vals, sibs, H)
        kbar[r] = torch.maximum(kbar.get(r, torch.zeros(H, dtype=torch.float64)), k)
    D = dag.depth(out)
    return eps_bar * (D + 1) * sum(kbar.values()) * SAFETY, D


def t2_uniform(eps_bar: float, depth: int, rho: float) -> float:
    """Uniform-contraction corollary eps_bar (D+1)/(1-rho). Refuses rho >= 1:
    no context-independent bound exists without cumulative contraction."""
    if not (0 <= rho < 1):
        raise ValueError("uniform-contraction corollary requires 0 <= rho < 1")
    return eps_bar * (depth + 1) / (1 - rho)


# ---------------------------------------------------------------- T3
def discrepancy_bound(E_P, E_D):
    """T3: ||hat h^P - hat h^D|| <= E_P + E_D (triangle inequality)."""
    return E_P + E_D
