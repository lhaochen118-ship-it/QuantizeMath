"""CPU reference. Lower triangular convention, process d-1,...,0.
blocks are listed in coordinate order (last block quantized first).
"""

import numpy as np
from scipy.linalg import block_diag, solve_triangular
from scipy.special import gammaln


def blocks_of(parts):
    a = 0
    for b in parts:
        if not isinstance(b, (int, np.integer)) or b <= 0:
            raise ValueError("positive integer width required")
        yield a, b, slice(a, a + b)
        a += b


def coefficients(n, a, b):
    """Return optimal unit-product diagonal, corrected and plug-in mean per coordinate."""
    if n <= a + b:
        if a == 0 and b == 1:
            return np.ones(1), 1.0, 1.0
        raise ValueError("infinite minimax risk for the full problem")
    k = np.arange(n - a, n - a - b, -1, dtype=float)
    z = k[0] + 2 / b
    log_c = np.log(2.0) + (gammaln(k / 2 + 1 / b) - gammaln(k / 2)).sum()
    j = np.arange(1, b + 1)
    h = (n - 1) / (n - a - 1) * (z - 1) / ((z - j) * (z - j - 1))
    geom = np.exp(np.log(h).mean())
    return geom / h, float(np.exp(log_c) * geom), float(np.exp(log_c) * h.mean())


def risk(n, parts, T=None, correct=True):
    """T=chol(Sigma) lower. Without T return sup over Sigma."""
    if not parts:
        raise ValueError("empty partition")
    list(blocks_of(parts))
    if not isinstance(n, (int, np.integer)) or n < 0:
        raise ValueError("sample count")
    if T is not None and (
        T.shape != (sum(parts), sum(parts))
        or not np.isfinite(T).all()
        or (T.diagonal() <= 0).any()
        or np.any(np.triu(T, 1))
    ):
        raise ValueError("expected a lower Cholesky factor")
    if sum(parts) == 1:
        return 1.0
    if n <= sum(parts):
        return np.inf
    weights = []
    values = []
    for a, b, s in blocks_of(parts):
        values.append(coefficients(n, a, b)[1 if correct else 2])
        if T is not None:
            weights.append(b * np.exp(2 * np.log(T.diagonal()[s]).mean()))
    return max(values) if T is None else np.average(values, weights=weights)


def factor(S, n, parts, correct=True):
    """Return lower B with M=B.T@B, S may be the Gram or normalized Gram."""
    d = len(S)
    if not isinstance(n, (int, np.integer)) or n < 1 or (d > 1 and n <= d):
        raise ValueError("need n>d for this implementation when d>1")
    if not parts or sum(parts) != d or S.shape != (d, d) or not np.all(np.isfinite(S)):
        raise ValueError("bad shape, partition or nonfinite")
    if not np.allclose(S, S.T, rtol=1e-12, atol=1e-13):
        raise ValueError("asymmetry")
    L = np.linalg.cholesky(S)
    v = np.empty(d)
    for a, b, s in blocks_of(parts):
        diag = coefficients(n, a, b)[0] if correct else np.ones(b)
        v[s] = np.exp(np.log(L.diagonal()[s]).mean()) * np.sqrt(diag)
    return solve_triangular(L.T, np.diag(v), lower=False).T


def _gmd_lower(D):
    """For |det D|=1, obtain V.T D U lower unit. GMD applied to D.T."""
    U, s, Vt = np.linalg.svd(D.T)
    V = Vt.T.copy()
    for i in range(len(s) - 1):

        def swap(j, k):
            s[[j, k]] = s[[k, j]]
            U[:, [j, k]] = U[:, [k, j]]
            V[:, [j, k]] = V[:, [k, j]]

        swap(i, i + int(np.argmax(s[i:])))
        j = i + 1 + int(np.argmin(s[i + 1 :]))
        x, y = s[i], s[j]
        if x - y < 1e-13:
            break
        c = np.sqrt(np.clip((1 - y * y) / (x * x - y * y), 0.0, 1.0))
        t = np.sqrt(max(0.0, 1 - c * c))
        V[:, [i, j]] = V[:, [i, j]] @ np.array([[c, -t], [t, c]])
        U[:, [i, j]] = (
            U[:, [i, j]]
            @ np.array([[x * c, -y * t], [y * t, x * c]])
            / np.hypot(x * c, y * t)
        )
        s[i], s[j] = 1.0, x * y
    return V.T, U


def realize(B, parts):
    if sum(parts) != len(B) or not np.isfinite(B).all():
        raise ValueError("width")
    pairs = [_gmd_lower(B[s, s]) for a, b, s in blocks_of(parts)]
    P = block_diag(*(p for p, u in pairs))
    R = block_diag(*(u.T for p, u in pairs))
    C = P @ B @ R.T
    if max(np.max(np.abs(np.triu(C, 1))), np.max(abs(C.diagonal() - 1))) > 1e-8:
        raise ArithmeticError("GMD unstable or infeasible")
    C = np.tril(C, -1) + np.eye(len(B))
    return C, R


def quantize(W, C, R, bits=None, step=None, rng=None):
    """Return effective weights, instantaneous errors, row scales, clipping frequency.
    rng present means subtractive dither with infinite grid and supplied scalar step.
    """
    Z = W @ R.T
    if rng is None:
        if bits is None or bits < 2:
            raise ValueError("bits")
        qmax = 2 ** (bits - 1) - 1
        delta = np.abs(Z).max(1) / qmax
        delta = np.where(delta > 0, delta, 1.0)
    else:
        if step is None or step <= 0:
            raise ValueError("step")
        delta = np.full(len(Z), step)
    E = np.zeros_like(Z)
    clipped = 0
    for j in reversed(range(Z.shape[1])):
        v = Z[:, j].copy()
        u = 0.0 if rng is None else rng.uniform(-0.5, 0.5, len(Z))
        z = np.rint(v / delta + u)
        if rng is None:
            clipped += np.count_nonzero(abs(z) > qmax)
            z = z.clip(-qmax, qmax)
        Z[:, j] = delta * (z - u)
        E[:, j] = Z[:, j] - v
        Z[:, :j] += E[:, j, None] * C[j, :j]
    return Z @ R, E, delta, clipped / W.size
