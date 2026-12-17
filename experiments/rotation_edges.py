"""Boundary, independent formulas, deterministic counterexamples. No model download."""

import numpy as np
from scipy.special import gammaln

from qcalib.core import gptq, round_quantizer
from qcalib.rotation_risk import (
    blocks_of,
    coefficients,
    factor,
    quantize,
    realize,
    risk,
)


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-10)


rng = np.random.default_rng(119)
for d in [2, 3, 7, 12, 32, 128]:
    n = d + 1
    k = np.arange(2, d + 2) / 2
    c = 2 * np.exp((gammaln(k + 1 / d) - gammaln(k)).sum())
    close(risk(n, [d], correct=False), c * d / 2)
    for b in {1, 2, d}:
        close(coefficients(n, d - b, b)[1], d / b * risk(b + 1, [b]))
    X = rng.standard_normal((n, d))
    S = X.T @ X + np.eye(d) * 0.1
    # GPTQ in the repository processes columns in ascending order.
    C, R = realize(factor(S, n, [1] * d), [1] * d)
    W = rng.normal(size=(13, d))
    Q, E, s, _ = quantize(W, C, R, bits=4)
    original = gptq(W[:, ::-1], S[::-1, ::-1], round_quantizer(s, 7))
    close(Q, original[:, ::-1])
    # Test the normalized mixture of two opposite orientations.
    B = factor(S, n, [d])
    D = factor(S[::-1, ::-1], n, [d])[:, ::-1]
    M = (B.T @ B + D.T @ D) / 2
    g = np.exp(np.linalg.slogdet(M)[1] / d)
    assert g >= 1 - 1e-10
    close(np.linalg.slogdet(M / g)[1], 0.0)
    assert np.linalg.eigvalsh(M - M / g).min() > -1e-9
    # Relative scale equivariance is a matrix equality for one block.
    T = np.tril(rng.normal(size=(d, d)) * 0.03, -1) + np.diag(rng.uniform(0.7, 1.4, d))
    close(factor(T @ S @ T.T, n, [d]) @ T, np.exp(np.log(T.diagonal()).mean()) * B)
    # Check row-wise identity of the prior integrand, including arbitrary cross-block action.
    parts = [1, d - 1]
    A = np.linalg.cholesky(S)
    L = T @ A
    F = np.eye(d) + np.tril(rng.normal(size=(d, d)), -1)
    total = 0.0
    for a, b, s in blocks_of(parts):

        def gj(P):
            return np.exp(2 * np.log(P.diagonal()[s]).mean())

        H = (F @ L)[s] / np.sqrt(gj(L))
        total += gj(T) * gj(A) * np.linalg.norm(H @ np.linalg.inv(A)) ** 2
    close(total, np.linalg.norm(F @ T) ** 2)
print(
    "PASS boundary, native GPTQ reversal, symmetrization, equivariance, prior integrand"
)
# Positive-part nonnegativity, conditional on the magnitudes in the diagonal loss basis
for _ in range(200):
    y = abs(rng.normal(size=6))
    mu = rng.normal(size=6)
    s = -rng.uniform(0.01, 3)
    gap = s * s * y * y - 2 * s * mu * y * np.tanh(y * mu)
    assert (gap >= 0).all()
w = np.array([[1.0, 0.0]])
O = np.array([[2.0, -1.0], [1.0, 2.0]]) / np.sqrt(5)
close(np.sum((quantize(w, np.eye(2), O, bits=2)[0] - w) ** 2), 0.2)
close(quantize(w, np.eye(2), np.eye(2), bits=2)[0], w)
print("PASS sign pairing and finite-grid counterexample")

# S18. Concentration of the true oracle weight on either block.
p = [2, 2]
k = np.array([coefficients(9, a, 2)[1] for a in [0, 2]])
for t in [1, 2, 4]:
    for sign in [1, -1]:
        T = np.diag(np.exp(t * sign * np.array([1, 1, -1, -1])))
        observed = abs(risk(9, p, T) - k[int(sign < 0)])
        assert abs(observed - abs(k[0] - k[1]) / (1 + np.exp(4 * t))) < 1e-12


# S19. Forward-mode dual numbers for the (v,U) right-translation Jacobian.
class Dual:
    def __init__(self, x, g=0.0):
        self.x, self.g = x, g

    def __add__(self, z):
        if not isinstance(z, Dual):
            z = Dual(z)
        return Dual(self.x + z.x, self.g + z.g)

    def __mul__(self, z):
        if not isinstance(z, Dual):
            z = Dual(z)
        return Dual(self.x * z.x, self.x * z.g + z.x * self.g)

    def exp(self):
        return Dual(np.exp(self.x), np.exp(self.x) * self.g)


for k0 in [2, 3]:
    # Block {1,2} targeted. Probe its log center with interior off-diagonals.
    v, w, u, a, b, c = [
        Dual(x, g)
        for x, g in zip([k0 * k0, k0 * k0, 0.0, 0.25, -0.5, 0.125], np.eye(6))
    ]
    r = (w + v * (-1)).exp()
    q = (u + w * (-1)).exp()
    h = (u + v * (-1)).exp()
    out = [
        v,
        w + np.log(2.0),
        u + np.log(0.5),
        a + r * 0.3,
        b + q * 0.2,
        c + b * r * 0.3 + h * (-0.2),
    ]
    jac = np.array([x.g for x in out])
    expected = np.eye(6)
    expected[3, :2] = [-0.3, 0.3]
    expected[4, 1:3] = np.exp(-k0 * k0) * np.array([-0.2, 0.2])
    expected[5, [0, 1, 2, 4]] = [
        0.15 + 0.2 * np.exp(-k0 * k0),
        -0.15,
        -0.2 * np.exp(-k0 * k0),
        0.3,
    ]
    assert abs(np.linalg.det(jac) - 1) < 1e-10 and np.max(abs(expected - jac)) < 1e-10
print("PASS S18 and S19")
