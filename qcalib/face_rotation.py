"""Public low-rank Cayley code for integer points on the boundary of a box."""

import numpy as np


def unit(x):
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(n).all() or (n <= 0).any():
        raise ValueError("nonzero finite rows required")
    return x / n


def cost_bits(d, h):
    if d < 2 or h < 0 or not isinstance(h, int):
        raise ValueError("invalid shape")
    return (d - 1).bit_length() + (d - 1) * h


def cayley(j, w):
    # Column convention. T = e_j w^T - w e_j^T, w[j]=0.
    d = len(w)
    if not (0 <= j < d and w[j] == 0):
        raise ValueError("invalid pivot")
    u = np.eye(d)[j]
    T = np.outer(u, w) - np.outer(w, u)
    # T^3=-||w||^2 T
    return np.eye(d) + 2 * (T + T @ T) / (1 + w @ w)


def address(j, w, q, h):
    d = len(w)
    cost_bits(d, h)
    m = 1 << h
    radius = np.sqrt(d - 1) / q
    if np.max(abs(w)) > radius * (1 + 1e-12) or w[j] != 0:
        raise ArithmeticError("out of chart")
    digits = np.minimum(
        m - 1, np.maximum(0, np.floor((w / radius + 1) * m / 2))
    ).astype(int)
    word = int(j)
    for i, t in enumerate(digits):
        if i != j:
            word = word * m + int(t)
    return word


def rotation(word, d, q, h):
    width = cost_bits(d, h)
    if q < 1 or not isinstance(word, int) or not 0 <= word < 1 << width:
        raise ValueError("invalid word")
    j = word >> ((d - 1) * h)
    if j >= d:
        raise ValueError("reserved address")
    w = np.zeros(d)
    for i in reversed(range(d)):
        if i != j:
            word, t = divmod(word, 1 << h)
            w[i] = np.sqrt(d - 1) / q * ((2 * t + 1) / (1 << h) - 1)
    return cayley(j, w)


def anchor(x, q):
    v = unit(x)
    j = int(abs(v).argmax())
    z = np.rint(v * (q / abs(v[j]))).astype(int)
    u = unit(z)
    w = (u - v) / (u[j] + v[j])
    w[j] = 0
    return j, w, z


def encode(x, q, h):
    if not isinstance(q, int) or q < 1 or np.ndim(x) != 1:
        raise ValueError("invalid input")
    j, w, z = anchor(x, q)
    return address(j, w, q, h), z


def decode(word, z, q, h):
    if z.dtype.kind != "i" or np.ndim(z) != 1 or max(abs(z)) != q:
        raise ValueError("expected signed integer boundary point")
    return rotation(word, len(z), q, h) @ unit(z)


def separation(d, q):
    return 1 / ((d + np.sqrt(d)) * q)
