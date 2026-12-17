"""V5.1 reuse V4.1 binary payloads. No re-evaluation of existing baselines."""

import hashlib
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
from bounded_real import OUT, inputs
from pythia_cpu import forward

from qcalib.bounded_rotation import row_gap, worst_gap
from qcalib.byte_budget import expand
from qcalib.finite_rotation import loss
from qcalib.sign_rotation import unpack

BUDGET = Path("experiments/results/budget")
MODES = ("strong", "nominal", "endpoints", "robust")


def sweep(Z, scale, W, R, A, bits):
    peak = 2 ** (bits - 1) - 1
    H = R @ A @ R.T
    Z = Z.copy()
    E = Z * scale - W @ R.T
    start = loss(E, H)
    for _ in range(2):
        for j in reversed(range(Z.shape[1])):
            s = scale[:, j]
            change = np.divide(E @ H[j], H[j, j] * s, out=np.zeros_like(s), where=s > 0)
            new = np.rint(Z[:, j] - change).clip(-peak, peak)
            E[:, j] += (new - Z[:, j]) * s
            Z[:, j] = new
    assert loss(E, H) <= start + 1e-9
    return Z


def trial(r):
    i, b = r["layer"], r["bits"]
    buf = (cache / r["file"]).read_bytes()
    assert hashlib.sha256(buf).hexdigest() == r["sha"]
    Q, raw, R = unpack(buf, return_rotation=True)
    W = weights[f"layers.{i}.mlp.dense_h_to_4h.weight"]
    S = grams["cal"][i]

    def center(rel):
        return S + rel * np.eye(len(S)) * np.trace(S) / len(S)

    scale = expand(
        np.frombuffer(raw[-10240:], dtype="<f2").reshape(1024, 5).astype(float)
    )
    peak = 2 ** (b - 1) - 1
    Z = (
        np.unpackbits(
            np.frombuffer(raw[4:-10240], dtype="u1"), bitorder="little"
        ).reshape(1024, 256, b)
        @ (1 << np.arange(b))
        - peak
    ).astype(float)
    np.testing.assert_allclose((Z * scale) @ R, Q, atol=1e-12, rtol=0)
    cand = np.stack(
        [Z] + [sweep(Z, scale, W, R, center(rel), b) for rel in (0.1, 0.3, 1.0)]
    )
    errors = (cand * scale) @ R - W
    costs = np.sum((errors @ center(0.1)) * errors, axis=-1)
    results = []
    for mode in MODES:
        if mode == "strong":
            take = np.full(len(W), 3)
        else:
            permitted = np.ones_like(costs, dtype=bool)
            if mode in ("endpoints", "robust"):
                for j in (1, 2, 3):
                    for t in (0.01, 1.0):
                        permitted[j] &= (
                            row_gap(
                                errors[0],
                                errors[j],
                                center(t),
                                1.02 if mode == "robust" else 1.0,
                            )
                            <= 0
                        )
            take = np.argmin(np.where(permitted, costs, np.inf), axis=0)
        chosen = cand[take, np.arange(len(W))]
        packed = np.packbits(
            ((chosen.astype("i2") + peak)[..., None] >> np.arange(b)) & 1,
            bitorder="little",
        ).tobytes()
        payload = buf[:4] + packed + buf[-10240:]
        assert len(payload) == r["size"]
        U, _ = unpack(payload)
        E = U - W
        np.testing.assert_allclose(
            E, errors[take, np.arange(len(W))], atol=1e-12, rtol=0
        )
        old = Q - W
        delta = E.T @ E - old.T @ old
        gaps = []
        for t in (0.01, 1.0):
            T = np.linalg.cholesky(center(t))
            gaps.append(worst_gap(T.T @ delta @ T, 1.02) / loss(old, center(t)))
        info = dict(
            layer=i,
            bits=b,
            mode=mode,
            changed=int(np.any(chosen != Z, axis=1).sum()),
            gap=gaps,
            sha=hashlib.sha256(payload).hexdigest(),
            size=len(payload),
        )
        for k in ("alice", "frank"):
            G = grams[k][i]
            info[k] = loss(E, G) / loss(W, G)
        results.append((info, U))
    return results


def score(pair):
    b, mode = pair
    mats = [quant[b, mode, i] for i in range(6)]
    return f"{b}.{mode}", {
        k: forward(tests[k], weights, mats)[1] for k in ("alice", "frank")
    }


if __name__ == "__main__":
    cache = Path(sys.argv[2])
    weights, grams, tests = inputs(Path(sys.argv[1]), with_model=True)
    base = json.loads((BUDGET / "sign.json").read_text())
    work = [r for r in base["rows"] if r["offset"] == 8192]
    pool = mp.get_context("fork").Pool
    with pool(6) as p:
        pairs = sum(p.map(trial, work), [])
    quant = {(r["bits"], r["mode"], r["layer"]): u for r, u in pairs}
    with pool(3) as p:
        nll = dict(p.map(score, [(b, m) for b in (3, 4) for m in MODES]))
    (OUT / "grid.json").write_text(
        json.dumps(dict(rows=[r for r, u in pairs], nll=nll), allow_nan=False, indent=1)
        + "\n"
    )
