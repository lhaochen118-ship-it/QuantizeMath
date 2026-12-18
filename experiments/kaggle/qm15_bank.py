import json

import numpy as np


def haar(d, k, rng):
    u, r = np.linalg.qr(rng.normal(size=(k, d, d)))
    u *= np.sign(r.diagonal(axis1=-2, axis2=-1))[:, None, :]
    u[:, :, 0] *= np.sign(np.linalg.det(u))[:, None]
    return u


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def rays(y, q):
    a = y / np.abs(y).max(-1, keepdims=True)
    best = np.full(y.shape[:-1], np.inf)
    out = np.zeros_like(y)
    for b in range(1, q + 1):
        v = unit(np.rint(b * a))
        cost = ((y - v) ** 2).sum(-1)
        win = cost < best
        out[win] = v[win]
        best = np.minimum(best, cost)
    return out, best


def group(d, q, rng):
    allrows = []
    for _ in range(8):
        x = unit(rng.normal(size=(512, d)))
        U = haar(d, 3, rng)
        _, err = rays(x @ U, q)
        allrows.append(
            [float(err[:k].mean(-1).min()) for k in (2, 3)]
            + [float(err[:k].min(0).mean()) for k in (2, 3)]
        )
    return dict(d=d, q=q, cost=allrows)


def refine(d, q, rng):
    rho = q ** (-d / (d - 1))
    x = unit(rng.normal(size=(256, d)))
    U = haar(d, 8, rng)
    y = x @ U
    v, e = rays(y, q)
    k = e.argmin(axis=0)
    y = y[k, np.arange(len(k))]
    v = v[k, np.arange(len(k))]
    j = np.eye(d)[np.abs(y).argmax(1)]
    w = (v - y) / ((v + y) * j).sum(-1, keepdims=True)
    w *= 1 - j

    def apply(w):
        T = j[:, :, None] * w[:, None, :] - w[:, :, None] * j[:, None, :]
        R = np.eye(d) + 2 * (T + T @ T) / (1 + (w * w).sum(1)[:, None, None])
        assert np.allclose(R @ R.transpose(0, 2, 1), np.eye(d))
        return (R @ v[:, :, None])[:, :, 0]

    assert np.max(np.abs(apply(w) - y)) < 1e-10
    approx = np.clip(np.rint(8 * w / rho), -8, 8) * rho / 8
    new = ((apply(approx) - y) ** 2).sum(-1)
    old = e.min(0)
    return dict(d=d, q=q, before=old.tolist(), after=np.minimum(old, new).tolist())


if __name__ == "__main__":
    data = dict(numpy=np.__version__)
    for name, func, seed, qs in [
        ("refine", refine, 1515, [4, 8, 16, 32]),
        ("group", group, 1516, [4, 8, 16, 32, 64]),
    ]:
        rng = np.random.default_rng(seed)
        data[name] = [
            func(d, q, rng)
            for d in ([3, 4, 5] if name == "refine" else [2, 3, 4, 5])
            for q in qs
        ]
    with open("bank15.json", "w") as f:
        json.dump(data, f)
