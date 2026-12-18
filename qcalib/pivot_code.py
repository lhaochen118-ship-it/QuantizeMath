"""Constructive rotation-index upper bound. Small dimensions only, offline C."""

from functools import lru_cache
from itertools import product
from math import ceil, sqrt

import numpy as np
from scipy.linalg import block_diag, solve_triangular

from qcalib.rotation_risk import blocks_of


@lru_cache(maxsize=32)
def net(m, K0):
    """One representative per antipodal pair on the integer cube boundary."""
    if m < 2 or K0 < 1 or not np.isfinite(K0):
        raise ValueError("invalid dimension or bound")
    N = ceil(sqrt(m * (m - 1) * K0 / 2))
    if (2 * N + 1) ** m > 2_000_000:
        raise ValueError("small-d reference only: cube enumeration too large")
    points = np.array(
        [
            x
            for x in product(range(-N, N + 1), repeat=m)
            if max(map(abs, x)) == N and next(t for t in x if t) > 0
        ],
        float,
    )
    points /= np.linalg.norm(points, axis=1, keepdims=True)
    assert len(points) == ((2 * N + 1) ** m - (2 * N - 1) ** m) // 2
    points.flags.writeable = False
    return points


def arc(u, v, t):
    if u @ v < 0:
        v = -v
    x = (1 - t) * u + t * v
    return x / np.linalg.norm(x)


def completion(x):
    # Stable Householder: the first row is x up to sign.
    w = x.copy()
    w[0] += 1 if x[0] >= 0 else -1
    return np.eye(len(x)) - 2 * np.outer(w, w) / (w @ w)


def widths(parts, h, K0):
    if not isinstance(h, int) or h < 0 or not parts:
        raise ValueError("invalid precision or partition")
    return [
        (len(net(m, K0)) - 2).bit_length() + h
        for _, b, _ in blocks_of(parts)
        for m in range(b, 1, -1)
    ]


def schur(H, j):
    if not j:
        return H
    return H[j:, j:] - H[j:, :j] @ np.linalg.solve(H[:j, :j], H[:j, j:])


def point(m, K0, h, word):
    U = net(m, K0)
    i = word >> h
    if not 0 <= i < len(U) - 1:
        raise ValueError("invalid arc id")
    t = ((word % (1 << h)) + 0.5) / (1 << h)
    return completion(arc(U[i], U[i + 1], t))


def encode(Q, parts, h, K0):
    sizes = iter(widths(parts, h, K0))
    if (
        Q.shape != (sum(parts),) * 2
        or not np.allclose(Q, Q.T)
        or np.linalg.cond(Q) > K0 * (1 + 1e-10)
    ):
        raise ValueError("invalid proxy")
    L = np.linalg.cholesky(Q)
    stream = 0
    for _, b, s in blocks_of(parts):
        A = L[s, s] @ L[s, s].T
        for m in range(b, 1, -1):
            U = net(m, K0)
            # Subtract I*g first for stability near isotropy.
            D = A - np.eye(m) * np.exp(np.linalg.slogdet(A)[1] / m)
            vals = np.einsum("ij,ij->i", U @ D, U)
            ids = np.flatnonzero((vals[1:] >= 0) != (vals[:-1] >= 0))
            if len(ids):
                i = int(ids[0])
            elif np.linalg.norm(D) < 1e-11 * np.linalg.norm(A):
                i = 0
            else:
                raise ArithmeticError("sphere bracket missing")
            k = 0
            for j in range(h):
                x = arc(U[i], U[i + 1], (k + 0.5) / (1 << j))
                k = 2 * k + int((x @ D @ x >= 0) == (vals[i] >= 0))
            word = (i << h) + k
            width = next(sizes)
            assert 0 <= word < (1 << width)
            stream = (stream << width) + word
            R = point(m, K0, h, word)
            A = schur(R @ A @ R.T, 1)
    return stream


def decode(stream, parts, h, K0):
    sizes = widths(parts, h, K0)
    bits = sum(sizes)
    if not isinstance(stream, int) or not 0 <= stream < (1 << bits):
        raise ValueError("invalid bitstream")
    sizes = iter(sizes)
    blocks = []
    for _, b, _ in blocks_of(parts):
        R = np.eye(b)
        for m in range(b, 1, -1):
            width = next(sizes)
            bits -= width
            word = (stream >> bits) % (1 << width)
            R[-m:] = point(m, K0, h, word) @ R[-m:]
        blocks.append(R)
    return block_diag(*blocks)


def action(Q, R):
    L = np.linalg.cholesky(R @ Q @ R.T)
    return np.diag(L)[:, None] * solve_triangular(L, R, lower=True)
