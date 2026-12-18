"""V7.3. Standalone payload with a 32-bit rotation per four input coordinates."""

import hashlib
import json
import multiprocessing as mp
import struct
import sys
from pathlib import Path

import numpy as np
from pivot_control import decode_givens, gmd, loss, reconstruct, stream
from smol_cpu import OUT, inputs, teacher, weights
from tokenizers import Tokenizer

from qcalib.bounded_rotation import project_gram
from qcalib.pivot_code import action, decode, encode
from qcalib.rotation_bits import split_bits

HEADER = struct.Struct("<4sIIBBBQ")
LAYERS = (0, 5, 11, 17, 23, 29)
SIZES = split_bits(6, 32)


def index(Q, scheme):
    if scheme == 0:
        return encode(Q, (4,), 3, 4).to_bytes(4, "big")
    theta = gmd(Q)
    ids = np.floor(theta * (1 << np.array(SIZES)) / np.pi).astype(int)

    def score(y):
        return loss(action(Q, reconstruct(y, SIZES)), Q)

    best = score(ids)
    for _ in range(2):
        for k, b in enumerate(SIZES):
            base = ids.copy()
            for step in (-1, 1):
                y = base.copy()
                y[k] = (y[k] + step) % (1 << b)
                l = score(y)
                if l < best:
                    ids, best = y, l
    return stream(ids, SIZES)


def matrices(meta, scheme):
    words = [meta[j : j + 4] for j in range(0, len(meta), 4)]
    return np.stack(
        [
            decode(int.from_bytes(w, "big"), (4,), 3, 4)
            if scheme == 0
            else decode_givens(w, SIZES)
            for w in words
        ]
    )


def noise(shape, mode, seed):
    return (
        np.random.default_rng(seed).uniform(-0.5, 0.5, shape)
        if mode in (0, 3)
        else np.zeros(shape)
    )


def unpack(buf):
    magic, m, g, b, scheme, mode, seed = HEADER.unpack_from(buf)
    if magic != b"QM73" or b not in (3, 4) or scheme > 1 or mode > 3:
        raise ValueError("invalid format")
    p = HEADER.size + 4 * g
    R = matrices(buf[HEADER.size : p], scheme)
    s = (
        np.frombuffer(buf, dtype="<f2", offset=p, count=g * m)
        .reshape(m, g)
        .astype(float)
    )
    p += 2 * g * m
    assert len(buf) == p + (m * g * 4 * b + 7) // 8
    z = np.unpackbits(
        np.frombuffer(buf, dtype="u1", offset=p), bitorder="little", count=m * g * 4 * b
    )
    code = z.reshape(m, g, 4, b) @ (1 << np.arange(b))
    assert np.max(code) < 2**b - 1
    Z = (code - (2 ** (b - 1) - 1) - noise(code.shape, mode, seed)) * s[:, :, None]
    return np.einsum("mgi,gij->mgj", Z, R).reshape(m, 4 * g), s


def pack(W, meta, R, C, b, scheme, mode, seed):
    m, d = W.shape
    g = d // 4
    k = 2 ** (b - 1) - 1
    X = W.reshape(m, g, 4)
    Z = np.einsum("mgi,gji->mgj", X, R)
    if mode == 2:
        s = np.maximum(np.max(abs(Z), axis=-1) / k, 2.0**-24).astype("<f2")
    else:
        floor = np.maximum(np.linalg.norm(X, axis=-1) / (k - 1.5), 2.0**-24)
        if mode == 3:
            margin = k - 0.5 * abs(np.tril(C, -1)).sum(axis=1)
            assert margin.min() > 0
            tight = np.maximum((abs(Z) / margin[None, :, :]).max(-1), 2.0**-24)
            assert (tight <= floor * (1 + 1e-10)).all()
            floor = tight
        s = floor.astype("<f2")
        mask = s.astype(float) < floor
        s[mask] = np.nextafter(s[mask], np.float16(np.inf))
        assert (s.astype(float) >= floor).all()
    assert np.isfinite(s).all()
    scale = s.astype(float)
    u = noise(Z.shape, mode, seed)
    z = np.zeros_like(Z, dtype="u1")
    clipped = 0
    for j in reversed(range(4)):
        q = np.rint(Z[:, :, j] / scale + u[:, :, j])
        clipped += int(np.count_nonzero(abs(q) > k))
        q = q.clip(-k, k)
        z[:, :, j] = q + k
        err = (q - u[:, :, j]) * scale - Z[:, :, j]
        Z[:, :, :j] += err[:, :, None] * C[:, j, :j]
    codes = np.packbits(
        (z[:, :, :, None] >> np.arange(b, dtype="u1")) & 1, bitorder="little"
    )
    buf = (
        HEADER.pack(b"QM73", m, g, b, scheme, mode, seed)
        + meta
        + s.tobytes()
        + codes.tobytes()
    )
    return buf, clipped


def trial(i):
    W = weights(params, i)["mlp.up_proj"]
    X = np.load(cache / f"{i}.npz")["mlp"]
    G = target[i]
    energy = np.sum((W @ G) * W)
    Q = [
        project_gram(x.T @ x / len(X), 4) for x in np.split(X, W.shape[1] // 4, axis=1)
    ]
    out = []
    for scheme in (0, 1):
        meta = b"".join(index(q, scheme) for q in Q)
        R = matrices(meta, scheme)
        F = np.stack([action(q, r) for q, r in zip(Q, R)])
        C = F @ R.transpose(0, 2, 1)
        assert np.max(np.linalg.norm(C, axis=1)) <= 2 + 1e-10
        np.testing.assert_allclose(
            np.triu(C), np.broadcast_to(np.eye(4), C.shape), atol=1e-10
        )
        coeff = np.array(
            [
                np.trace(f @ G[4 * j : 4 * j + 4, 4 * j : 4 * j + 4] @ f.T)
                for j, f in enumerate(F)
            ]
        )
        for b in (3, 4):
            seed = 730000 + i * 10 + b
            for mode in modes:
                buf, clipped = pack(W, meta, R, C, b, scheme, mode, seed)
                if mode != 2:
                    assert clipped == 0
                decoded, s = unpack(buf)
                E = decoded - W
                measured = np.sum((E @ G) * E, axis=1) / energy
                pred = s**2 @ coeff / (12 * energy)
                diff = measured - pred
                se = np.sqrt(diff @ diff)
                out.append(
                    dict(
                        layer=i,
                        method=["pivot", "givens"][scheme],
                        bits=b,
                        seed=seed,
                        mode=["dither", "fixed", "absmax", "tight"][mode],
                        size=len(buf),
                        sha=hashlib.sha256(buf).hexdigest(),
                        clipped=clipped,
                        mse=float(measured.sum()),
                        prediction=float(pred.sum()) if mode in (0, 3) else None,
                        se=float(se) if mode in (0, 3) else None,
                    )
                )
    return out


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4) or (len(sys.argv) == 4 and sys.argv[3] != "--tight"):
        raise ValueError("expected input root, cache and optionally --tight")
    modes = (3,) if len(sys.argv) == 4 else (0, 1, 2)
    root = Path(sys.argv[1])
    params, _ = inputs(root)
    base = json.loads((OUT / "smol.json").read_text())
    cache = Path(sys.argv[2]) / base["fingerprint"]
    tok = Tokenizer.from_file(str(root / "smol/tokenizer.json"))

    def tokens(file, start, n):
        ids = tok.encode((root / file).read_text(), add_special_tokens=False).ids
        return np.asarray(ids[start : start + n], dtype=np.int64).reshape(-1, 128)

    assert (
        hashlib.sha256(tokens("new/1342.txt", 32768, 512).tobytes()).hexdigest()
        == base["tokens"]["cal"]
    )
    test = tokens("input.txt", 65536, 1024)
    target = {}
    for i, data in teacher(test, params):
        if i in LAYERS:
            X = data["mlp"]
            target[i] = X.T @ X / len(X)
    with mp.get_context("fork").Pool(6) as pool:
        rows = sum(pool.map(trial, LAYERS), [])
    result = dict(test=hashlib.sha256(test.tobytes()).hexdigest(), rows=rows)
    (OUT / ("tight.json" if modes == (3,) else "finite.json")).write_text(
        json.dumps(result, allow_nan=False, indent=1) + "\n"
    )
