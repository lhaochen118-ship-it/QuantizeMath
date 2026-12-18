"""V8: one coordinate plane per pivot, m <= 4 and proxy condition <= 4."""

from itertools import combinations

import numpy as np

from qcalib.pivot_code import schur


def format_bits(d, budget):
    if not isinstance(budget, int) or not 2 <= d <= 4:
        raise ValueError("need integer budget and 2..4 coordinates")
    address = [(m * (m - 1) // 2 - 1).bit_length() for m in range(d, 1, -1)]
    q, r = divmod(budget - sum(address), d - 1)
    if q < 0 or q + (r > 0) > 44:
        raise ValueError("out of range for this FP64 reference")
    return [(p, q + (i < r)) for i, p in enumerate(address)]


def step(m, plane, angle, b):
    pairs = list(combinations(range(m), 2))
    if not 0 <= plane < len(pairs):
        raise ValueError("reserved plane")
    i, j = pairs[plane]
    t = angle * (np.pi / (1 << b))
    U = np.eye(m)[[i, j] + [v for v in range(m) if v not in (i, j)]]
    U[:2] = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]]) @ U[:2]
    return U


def decode(word, d, budget):
    if not isinstance(word, int) or not 0 <= word < 1 << budget:
        raise ValueError("invalid index")
    R = np.eye(d)
    remaining = budget
    for j, (p, b) in enumerate(format_bits(d, budget)):
        remaining -= p + b
        w = (word >> remaining) % (1 << (p + b))
        R[j:] = step(d - j, w >> b, w % (1 << b), b) @ R[j:]
    return R


def options(A, b):
    """For each feasible plane, bracket each root on the dyadic grid."""
    m = len(A)
    g = np.exp(np.linalg.slogdet(A)[1] / m)
    N = 1 << b
    choices = []
    for p, (i, j) in enumerate(combinations(range(m), 2)):
        center = (A[i, i] + A[j, j]) / 2
        cos = (A[i, i] - A[j, j]) / 2
        rad = np.hypot(cos, A[i, j])
        if abs(center - g) > rad + 1e-12 * g:
            continue
        if rad <= 1e-14 * g:
            ids = [0]
        else:
            alpha = np.arccos(np.clip((g - center) / rad, -1, 1))
            roots = (np.arctan2(A[i, j], cos) + np.array([-alpha, alpha])) / 2
            left = np.floor(roots * N / np.pi).astype(np.int64)
            ids = sorted(set(int(x) % N for x in np.r_[left, left + 1]))
        for k in ids:
            t = 2 * np.pi * k / N
            err = abs(center + cos * np.cos(t) + A[i, j] * np.sin(t) - g)
            choices.append((err, p, k))
    if not choices:
        raise ArithmeticError("no bracketing plane")
    return sorted(choices)


def encode(Q, budget, variant=0):
    A = np.asarray(Q, dtype=float)
    d = len(A)
    if A.shape != (d, d) or not np.allclose(A, A.T) or not np.isfinite(A).all():
        raise ValueError("symmetric matrix required")
    eig = np.linalg.eigvalsh(A)
    if eig[0] <= 0 or eig[-1] > 4 * eig[0] * (1 + 1e-10):
        raise ValueError("expected 0 < min eigenvalue and condition <= 4")
    A = A / eig[0]
    word = 0
    for p, b in format_bits(d, budget):
        choices = options(A, b)
        _, plane, k = choices[variant % len(choices)]
        variant //= len(choices)
        word = (word << (p + b)) + (plane << b) + k
        U = step(len(A), plane, k, b)
        A = schur(U @ A @ U.T, 1)
    return word
