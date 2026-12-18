"""V8. Only new plane codes. All older methods read from saved files."""

import hashlib
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import pivot_grid as pg
from pivot_control import loss
from smol_cpu import OUT, inputs, teacher, weights
from tokenizers import Tokenizer

from qcalib.bounded_rotation import project_gram
from qcalib.pivot_code import action
from qcalib.plane_code import decode, encode, format_bits


def test_shapes():
    rng = np.random.default_rng(81812)
    checks = 0
    err = 0
    for d in (2, 3, 4):
        for k in (1.0, 1.00001, 2.0, 4.0):
            for r in range(d + 1):
                for _ in range(8):
                    U = np.linalg.qr(rng.normal(size=(d, d)))[0]
                    eig = (
                        np.geomspace(1, k, d)
                        if not r
                        else np.r_[np.ones(d - r), np.full(r, k)]
                    )
                    A = (U * eig) @ U.T
                    R = decode(encode(A, 32), d, 32)
                    F = action(A, R)
                    err = max(
                        err,
                        np.linalg.norm(R @ R.T - np.eye(d)),
                        abs(abs(np.linalg.det(F)) - 1),
                    )
                    P = F @ A @ F.T
                    err = max(err, np.max(abs(P - np.diag(P.diagonal()))))
                    checks += 1
    # Rank-one depression in equal components. No plane hits the geometric mean.
    A = np.eye(4) - (1 - 1 / 64) * np.ones((4, 4)) / 4
    gap = 1 - (1 - 1 / 64) / 2 - np.linalg.det(A) ** 0.25
    assert gap > 0 and err < 1e-8
    return dict(cases=checks, err=err, outside_gap=gap)


def synthetic():
    ref = json.loads((OUT / "control.json").read_text())
    rng = np.random.default_rng(ref["seed"])
    results = {"oracle": [], "sample": []}
    for _ in ref["oracle"]:
        U = np.linalg.qr(rng.normal(size=(4, 4)))[0]
        S = (U * np.geomspace(1, 4, 4)) @ U.T
        X = rng.normal(size=(ref["n"], 4)) @ np.linalg.cholesky(S).T
        for tag, Q in [("oracle", S), ("sample", project_gram(X.T @ X / ref["n"], 4))]:
            scores = []
            for b in ref["bits"]:
                word = encode(Q, b)
                assert sum(sum(t) for t in format_bits(4, b)) == b
                buf = word.to_bytes((b + 7) // 8, "big")
                R = decode(int.from_bytes(buf, "big"), 4, b)
                scores.append(loss(action(Q, R), S))
            results[tag].append(scores)
    return dict(**results, bits=ref["bits"], seed=ref["seed"], checks=test_shapes())


def unpack(buf):
    magic, m, g, b, scheme, mode, seed = pg.HEADER.unpack_from(buf)
    assert magic == b"QM73" and scheme == 2 and b in (3, 4) and mode in (0, 2, 3)
    off = pg.HEADER.size
    ids = np.frombuffer(buf, dtype=">u4", count=g, offset=off)
    R = np.stack([decode(int(w), 4, 32) for w in ids])
    off += 4 * g
    s = (
        np.frombuffer(buf, dtype="<f2", count=m * g, offset=off)
        .reshape(m, g)
        .astype(float)
    )
    off += 2 * m * g
    assert len(buf) == off + (m * g * 4 * b) // 8 and (s > 0).all()
    z = np.unpackbits(np.frombuffer(buf, dtype="u1", offset=off), bitorder="little")
    code = z.reshape(m, g, 4, b) @ (1 << np.arange(b))
    assert np.max(code) < 2**b - 1
    y = (code - (2 ** (b - 1) - 1) - pg.noise(code.shape, mode, seed)) * s[:, :, None]
    return np.einsum("mgi,gij->mgj", y, R).reshape(m, 4 * g), s


def experiment(i):
    W = weights(params, i)["mlp.up_proj"]
    X = np.load(cache / f"{i}.npz")["mlp"]
    S = X.T @ X / len(X)
    H = target[i]
    energy = np.sum((W @ H) * W)
    Q = [project_gram(S[j : j + 4, j : j + 4], 4) for j in range(0, W.shape[1], 4)]
    out = []

    def get(ids, b, mode, tag):
        R = np.stack([decode(w, 4, 32) for w in ids])
        F = np.stack([action(q, r) for q, r in zip(Q, R)])
        C = F @ R.transpose(0, 2, 1)
        meta = b"".join(w.to_bytes(4, "big") for w in ids)
        seed = 730000 + i * 10 + b
        buf, clip = pg.pack(W, meta, R, C, b, 2, mode, seed)
        assert mode == 2 or clip == 0
        U, s = unpack(buf)
        E = U - W
        if tag is None:
            return E
        measured = np.sum((E @ H) * E, axis=1) / energy
        coeff = np.array(
            [
                np.trace(f @ H[4 * j : 4 * j + 4, 4 * j : 4 * j + 4] @ f.T)
                for j, f in enumerate(F)
            ]
        )
        pred = s**2 @ coeff / (12 * energy)
        out.append(
            dict(
                method=tag,
                mode={0: "dither", 2: "absmax", 3: "tight"}[mode],
                layer=i,
                bits=b,
                size=len(buf),
                sha=hashlib.sha256(buf).hexdigest(),
                clip=clip,
                mse=float(measured.sum()),
                pred=float(pred.sum()) if mode != 2 else None,
                se=float(np.linalg.norm(pred - measured)) if mode != 2 else None,
            )
        )
        return E

    ids = [encode(q, 32) for q in Q]
    for b in (3, 4):
        get(ids, b, 0, "plane")
        get(ids, b, 3, "plane")
        E = get(ids, b, 2, "plane")
        # Exploratory fallback. Select per block by calibration only, exact same index format.
        options = [ids, [0] * len(ids)] + [
            [encode(q, 32, v) for q in Q] for v in (1, 2, 3, 5, 7)
        ]
        best = np.array(ids)

        def cost(E):
            return np.array(
                [
                    np.sum(
                        (E[:, j : j + 4] @ S[j : j + 4, j : j + 4]) * E[:, j : j + 4]
                    )
                    for j in range(0, len(S), 4)
                ]
            )

        score = cost(E)
        for trial in options[1:]:
            new = cost(get(trial, b, 2, None))
            mask = new < score
            score[mask] = new[mask]
            best[mask] = np.array(trial)[mask]
        chosen = get(best.tolist(), b, 2, "selected")
        np.testing.assert_allclose(cost(chosen), score, atol=1e-10)
    return out


if __name__ == "__main__":
    root = Path(sys.argv[1])
    params, _ = inputs(root)
    base = json.loads((OUT / "smol.json").read_text())
    cache = Path(sys.argv[2]) / base["fingerprint"]
    tok = Tokenizer.from_file(str(root / "smol/tokenizer.json"))
    ids = tok.encode((root / "input.txt").read_text(), add_special_tokens=False).ids
    t = np.array(ids[65536:66560], dtype=np.int64).reshape(-1, 128)
    assert (
        hashlib.sha256(t.tobytes()).hexdigest()
        == json.loads((OUT / "finite.json").read_text())["test"]
    )
    target = {}
    for i, data in teacher(t, params):
        if i in pg.LAYERS:
            X = data["mlp"]
            target[i] = X.T @ X / len(X)
    with mp.get_context("fork").Pool(6) as pool:
        tasks = pool.map_async(experiment, pg.LAYERS)
        theory = synthetic()
        rows = sum(tasks.get(), [])
    (OUT / "plane.json").write_text(
        json.dumps(dict(theory=theory, rows=rows), allow_nan=False) + "\n"
    )
