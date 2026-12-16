"""T4: continuous convex bit allocation.

min_b sum_g n_g b_g  s.t.  sum_g A[k,g] 2^{-b_g} <= eps  (k = topologies),
b_min <= b_g <= b_max. Convex: 2^{-b} is convex, nonnegative sums and maxima
of convex functions are convex, objective linear, box convex.

Single constraint (K = 1): KKT gives b_g(lam) = clip(log2(lam ln2 a_g / n_g));
lam found by bisection (error is nonincreasing in lam).
Multi-constraint: solved with cvxpy (CLARABEL) as the trusted solver; a
scipy SLSQP solve is used as an independent cross-check.

Scope: the coefficients A[k,g] must be fixed certified bounds independent of
b (e.g. calibration-conditioned weights kappa_v H_v absmax_v); the realised
certificate is always recomputed after quantization.
"""
import numpy as np

LN2 = np.log(2.0)


def _bits(lam, a, n, bmin, bmax):
    raw = np.log2(np.maximum(lam * LN2 * a / n, 1e-300))
    return np.clip(raw, bmin, bmax)


def allocate_single(a, n, eps, bmin=2.0, bmax=16.0, tol=1e-13, iters=400):
    a = np.asarray(a, float); n = np.asarray(n, float)
    if np.any(a < 0) or np.any(n <= 0) or eps <= 0:
        raise ValueError("need a >= 0, n > 0, eps > 0")
    err = lambda b: float(np.sum(a * np.exp2(-b)))
    if err(np.full_like(a, bmin)) <= eps:
        return np.full_like(a, bmin), 0.0
    if err(np.full_like(a, bmax)) > eps:
        raise ValueError("infeasible: target below the b_max error")
    lo, hi = 0.0, 1.0
    while err(_bits(hi, a, n, bmin, bmax)) > eps:
        hi *= 2
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if err(_bits(mid, a, n, bmin, bmax)) > eps:
            lo = mid
        else:
            hi = mid
        if hi - lo <= tol * hi:
            break
    b = _bits(hi, a, n, bmin, bmax)
    assert err(b) <= eps * (1 + 1e-9)
    return b, hi


def kkt_residual(b, a, n, eps, lam, bmin=2.0, bmax=16.0):
    """Max violation of stationarity / complementary slackness / normal cone
    for the single-constraint problem (relative)."""
    b = np.asarray(b, float); a = np.asarray(a, float); n = np.asarray(n, float)
    g = n - lam * LN2 * a * np.exp2(-b)          # d/db of Lagrangian
    res = 0.0
    inter = (b > bmin + 1e-9) & (b < bmax - 1e-9)
    if inter.any():
        res = max(res, float(np.max(np.abs(g[inter]) / n[inter])))
    lowm = b <= bmin + 1e-9                         # need g >= 0 at lower bound
    if lowm.any():
        res = max(res, float(np.max(np.maximum(-g[lowm], 0) / n[lowm])))
    upm = b >= bmax - 1e-9                          # need g <= 0 at upper bound
    if upm.any():
        res = max(res, float(np.max(np.maximum(g[upm], 0) / n[upm])))
    slack = eps - float(np.sum(a * np.exp2(-b)))
    res = max(res, abs(lam * slack) / max(1.0, float(np.sum(n * b))))
    return res


def allocate_multi_cvxpy(A, n, eps, bmin=2.0, bmax=16.0):
    import cvxpy as cp
    A = np.atleast_2d(np.asarray(A, float)); n = np.asarray(n, float)
    b = cp.Variable(A.shape[1])
    cons = [(A / eps) @ cp.exp(-LN2 * b) <= 1, b >= bmin, b <= bmax]
    prob = cp.Problem(cp.Minimize(n @ b), cons)
    for solver in ("CLARABEL", "SCS"):
        try:
            prob.solve(solver=solver)
            break
        except cp.error.SolverError:
            continue
    if prob.status not in ("optimal", "optimal_inaccurate"):
        raise ValueError(f"cvxpy status {prob.status}")
    return np.asarray(b.value), float(prob.value)


def allocate_multi_scipy(A, n, eps, bmin=2.0, bmax=16.0, x0=None):
    from scipy.optimize import minimize
    A = np.atleast_2d(np.asarray(A, float)); n = np.asarray(n, float)
    G = A.shape[1]
    x0 = np.full(G, (bmin + bmax) / 2) if x0 is None else x0
    cons = [{"type": "ineq", "fun": (lambda b, k=k: (eps - A[k] @ np.exp2(-b)) / eps),
             "jac": (lambda b, k=k: A[k] * LN2 * np.exp2(-b) / eps)} for k in range(A.shape[0])]
    r = minimize(lambda b: n @ b, x0, jac=lambda b: n, bounds=[(bmin, bmax)] * G,
                 constraints=cons, method="SLSQP", options=dict(ftol=1e-14, maxiter=2000))
    return r.x, float(n @ r.x)
