"""Common rotations from a cyclic covering certificate."""

import json
from pathlib import Path

import numpy as np


def trial(q, r):
    n = q * q
    step = np.pi / (2 * n)
    a = np.arange(q + 1)
    rays = np.unique(np.arctan2(a[:, None], a[None, :]))  # includes both endpoints
    grid = np.arange(n) * step
    i = rays.searchsorted(grid, side="right")
    dist = np.minimum(grid - rays[i - 1], rays[i] - grid)
    k = n - 1 - n // (4 * r)
    tau = float(np.partition(dist, k)[k])
    bad = dist > tau
    assert 4 * r * bad.sum() <= n
    spec = np.fft.rfft(bad)
    count = np.zeros(n, dtype=int)
    shifts = []
    for _ in range(int(np.ceil(4 * r * np.log2(n))) + 1):
        w = np.exp2(count.astype(float))
        costs = np.fft.irfft(spec * np.fft.rfft(w).conj(), n=n)
        shift = int(costs.argmin())
        mask = np.roll(bad, -shift)
        assert 4 * r * w[mask].sum() <= w.sum()
        count += mask
        shifts.append(shift)
        if r * count.max() < len(shifts):
            break
    verify = np.zeros(n, dtype=int)
    for s in shifts:
        t = grid[(np.arange(n) + s) % n]
        pos = rays.searchsorted(t)
        verify += (np.abs(rays[pos] - t) > tau) & (np.abs(rays[pos - 1] - t) > tau)
    np.testing.assert_array_equal(count, verify)
    assert r * count.max() < len(shifts) and (tau + step / 2) * n <= 16 * r + 2
    return dict(
        q=q,
        r=r,
        threshold=tau,
        bound=tau + step / 2,
        shifts=shifts,
        max_bad=int(count.max()),
    )


if __name__ == "__main__":
    data = [trial(q, r) for q in [8, 16, 32, 64, 128] for r in [2, 4, 8]]
    Path("experiments/results/angular/schur/list.json").write_text(
        json.dumps(data, indent=1) + "\n"
    )
