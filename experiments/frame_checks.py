"""V8.3 geometry checks. No weights or benchmark required."""

import numpy as np
from frame_transfer import distances, proposals
from scipy.linalg import hadamard

from qcalib.pivot_code import action


def check_order():
    Q = np.eye(4)
    Q[0, 1] = Q[1, 0] = 0.5
    w = np.array([0.4, 0.35, 3.0, 0.0])
    frames = np.stack([np.eye(4), np.eye(4)[[1, 0, 2, 3]]])
    assert distances(frames)[0, 1] == 0
    for R, expected, loss in zip(
        frames, ([1, 0, 3, 0], [0, 1, 3, 0]), (0.2725, 0.3225)
    ):
        C = action(Q, R) @ R.T
        z = R @ w
        assert np.max(np.abs(z)) / 3 == 1
        codes = np.zeros(4)
        for j in range(3, -1, -1):
            codes[j] = np.rint(z[j]).clip(-3, 3)
            z[:j] += (codes[j] - z[j]) * C[j, :j]
        recovered = codes @ R
        np.testing.assert_array_equal(recovered, expected)
        e = recovered - w
        np.testing.assert_allclose(e @ Q @ e, loss, atol=1e-14, rtol=0)
    print("Zero frame distance, unequal reconstruction losses verified")


def test_frames():
    rng = np.random.default_rng(8301)
    R = np.stack([np.linalg.qr(rng.normal(size=(4, 4)))[0] for _ in range(36)])
    I = np.eye(4)
    R[:4] = [I, -I, I[::-1], hadamard(4) / 2]
    D = distances(R)
    np.testing.assert_allclose(D[:3, :3], 0, atol=1e-13)
    np.testing.assert_allclose(D[0, 3], 3, atol=1e-13)
    outer = (R[:, :, :, None] * R[:, :, None, :]).reshape(len(R), 4, 16)
    P = outer.transpose(0, 2, 1) @ outer
    reference = ((P[:, None] - P) ** 2).sum(axis=(2, 3)) / 2
    np.testing.assert_allclose(D, reference, atol=2e-13)
    assert D.min() >= 0 and D.max() <= 3 + 1e-12
    for U in R[4:]:
        Q = (U * np.array([1.0, 1.2, 2.0, 4.0])) @ U.T
        for scheme in (1, 2):
            ids, gaps = proposals(Q, scheme)
            assert all(len(set(row)) == 7 and 0 in row for row in ids)
            assert min(gaps) >= 0
    print("36 frames, 1296 projection pairs and 64 seven-ID checks OK")


if __name__ == "__main__":
    check_order()
    test_frames()
