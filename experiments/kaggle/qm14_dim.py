"""Haar rotations with simultaneous denominator search."""

import json

import numpy as np

rng = np.random.default_rng(1337)


def trial(d, q):
    rate = q ** (-d / (d - 1))
    eps = rate / (4 * d)
    target = np.eye(d) * eps
    target[:, 0] = 1
    target /= np.linalg.norm(target, axis=1, keepdims=True)
    sigma = np.linalg.svd(target, compute_uv=False)[-1]
    assert sigma >= eps / (2 * np.sqrt(d))
    assert (2 * eps) ** (d - 1) * (np.sqrt(d) * q) ** d < 1
    x = rng.normal(size=(64, d, d))
    x /= np.linalg.norm(x, axis=-1, keepdims=True)
    x = np.concatenate([x, target[None]])
    u, r = np.linalg.qr(rng.normal(size=(len(x), 16, d, d)))
    u *= np.sign(r.diagonal(axis1=-2, axis2=-1))[..., None, :]
    u[..., 0] *= np.sign(np.linalg.det(u))[..., None]
    assert np.allclose(np.linalg.det(u), 1)
    y = x[:, None] @ u
    slope = y / np.abs(y).max(-1, keepdims=True)
    best = np.full(y.shape[:-1], np.inf)
    for b in range(1, q + 1):
        z = np.rint(b * slope)
        assert np.abs(z).max() <= q
        z /= np.linalg.norm(z, axis=-1, keepdims=True)
        best = np.minimum(best, np.linalg.norm(y - z, axis=-1))
    witness = (best[-1] ** 2).mean(-1).min()
    assert witness >= (eps / (4 * d)) ** 2
    return dict(
        d=d,
        q=q,
        sigma=float(sigma),
        witness=float(witness),
        err=best[:-1].max(-1).min(-1).tolist(),
    )


if __name__ == "__main__":
    rows = [trial(d, q) for d in (3, 4, 5) for q in (4, 8, 16, 32, 64)]
    with open("dim.json", "w") as f:
        json.dump(dict(rows=rows, seed=1337, numpy=np.__version__), f)
