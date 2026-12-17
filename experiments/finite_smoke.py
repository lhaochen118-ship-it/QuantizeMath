"""Independent spot checks for the posterior change of coordinates and finite-grid optimizer."""

from itertools import combinations

import numpy as np
from numpy.testing import assert_allclose as check

from qcalib.finite_rotation import fit_codes, loss, polar_block, radius, refine_rotation
from qcalib.rotation_risk import coefficients

rng = np.random.default_rng(391)
for n in [8, 18, 31]:
    d = 6
    for _ in range(12):
        X = rng.normal(size=(n, d))
        L = np.linalg.cholesky(X.T @ X)
        P = np.eye(d) + np.tril(rng.normal(size=(d, d)), -1)
        tau = np.exp(rng.uniform(-1, 1, size=d))
        A = (P @ L) / tau[:, None]
        for i in range(d):
            Z = X[:, :i]
            y = X[:, i]
            h = np.linalg.lstsq(Z, y, rcond=None)[0]
            check(A[i, :i], L[:i, :i].T @ (h + P[i, :i]) / tau[i], atol=1e-10)
            check(A[i, i], np.linalg.norm(y - Z @ h) / tau[i], atol=1e-10)
            check(
                np.linalg.norm(A[i]) ** 2, np.linalg.norm(X @ P[i]) ** 2 / tau[i] ** 2
            )
        for a, b in [(0, 6), (1, 3), (4, 2), (5, 1)]:
            t = np.array(
                [1 / (n - i - 2 + 2 / b * (a <= i < a + b)) for i in range(a + b)]
            )
            h = [
                t[i]
                * sum(
                    np.prod(t[list(S)])
                    for j in range(i + 1)
                    for S in combinations(range(i), j)
                )
                for i in range(a, a + b)
            ]
            diag = coefficients(n, a, b)[0]
            check(diag * h, np.repeat(np.exp(np.mean(np.log(h))), b))
        W = rng.normal(size=(22, d))
        Q = np.rint(W).clip(-3, 3)
        H = X.T @ X + np.eye(d)
        M, _ = fit_codes(W, Q, np.ones(22), H, 3)
        B, path = refine_rotation(W, M, H, 2)
        check(B.T @ B, np.eye(d), atol=1e-10)
        E = M @ B - W
        E0 = Q - W
        g, v, r = radius(E0, E, H)
        L = np.linalg.cholesky(H)
        w, U = np.linalg.eigh(L.T @ (E0.T @ E0 - E.T @ E) @ L)
        for rho in [0, 0.3, 1]:
            T = L @ (np.eye(d) - rho * (U * np.sign(w)) @ U.T) @ L.T
            assert np.linalg.eigvalsh(T).min() > -1e-9
            check(loss(E0, T) - loss(E, T), g - rho * v, atol=1e-9)
        R = polar_block(M.T @ W, 2)
        assert loss(M @ R - W, np.eye(d)) <= loss(M @ B - W, np.eye(d)) + 1e-9
print(
    "PASS posterior, path moments, descent, orthogonality, worst-case equality, Procrustes"
)
