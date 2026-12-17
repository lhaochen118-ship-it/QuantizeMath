"""Offline Pythia layer-0 pilot, not an end-to-end evaluation."""

import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import scipy
import tokenizers
from scipy.linalg import hadamard

from qcalib.core import feedback_matrix
from qcalib.rotation_risk import factor, quantize, realize

root = Path(sys.argv[1])
version = sys.argv[2]
assert version in ("v1", "v2")
hashes = {
    f: hashlib.sha256((root / f).read_bytes()).hexdigest()
    for f in ["config.json", "model.safetensors", "input.txt", "tokenizer.json"]
}
assert list(hashes.values()) == [
    "f97f966a66c444890ed461fff2a51eefb15d74303df05b948124719f199b0b17",
    "116a02532db461f91386a5b20f942ff2c8d4de7341e21b55caafc3d7b25f49a1",
    "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed",
    "870f4e2baa6b683221fa52004d5d6f40ab8c9d31961617304b78c910c2c3caf2",
]
conf = json.loads((root / "config.json").read_text())
assert conf["use_parallel_residual"] and conf["hidden_size"] == 128
ids = (
    tokenizers.Tokenizer.from_file(str(root / "tokenizer.json"))
    .encode((root / "input.txt").read_text())
    .ids
)
raw = (root / "model.safetensors").read_bytes()
offset = 8 + int.from_bytes(raw[:8], "little")
hdr = json.loads(raw[8:offset])


def load(key):
    h = hdr["gpt_neox." + key]
    a, b = h["data_offsets"]
    assert h["dtype"] == "F16"
    return (
        np.frombuffer(raw[offset + a : offset + b], dtype="<f2")
        .reshape(h["shape"])
        .astype(float)
    )


E = load("embed_in.weight")
a = load("layers.0.post_attention_layernorm.weight")
b = load("layers.0.post_attention_layernorm.bias")
W = load("layers.0.mlp.dense_h_to_4h.weight")


def features(tokens):
    z = E[tokens]
    return (z - z.mean(1, keepdims=True)) / np.sqrt(
        z.var(1, keepdims=True) + conf["layer_norm_eps"]
    ) * a + b


Y = features(ids[-8192:] if version == "v1" else ids[-16384:-8192])
G = Y.T @ Y / len(Y)
norm = np.sum((W @ G) * W)
d = 128
I = np.eye(d)
H = hadamard(d) / np.sqrt(d)


def design(X):
    n = len(X)
    S = X.T @ X / n
    u = np.trace(S) / d
    if version == "v2":
        A = S + u * I
        for name, rot in [("fixed1", I), ("had1", H)]:
            Q = rot @ A @ rot.T
            yield name, feedback_matrix(Q[::-1, ::-1])[::-1, ::-1], rot
        B = factor(A, n, [d])
        Br = factor(A[::-1, ::-1], n, [d])[:, ::-1]
        M = (B.T @ B + Br.T @ Br) / 2
        L = np.linalg.cholesky(M[::-1, ::-1]).T[::-1, ::-1]
        L /= np.exp(np.log(L.diagonal()).mean())
        np.testing.assert_allclose(
            L.T @ L, M / np.exp(np.linalg.slogdet(M)[1] / d), atol=1e-10
        )
        for name, F in [
            ("plug1", factor(A, n, [d], False)),
            ("correct1", B),
            ("sym1", L),
        ]:
            yield name, *realize(F, [d])
        return
    A = S + 0.01 * u * I
    yield "rtn", I, I
    for name, rot, reg in [
        ("fixed01", I, 0.01),
        ("fixed1", I, 1.0),
        ("had01", H, 0.01),
    ]:
        Q = rot @ (S + reg * u * I) @ rot.T
        yield name, feedback_matrix(Q[::-1, ::-1])[::-1, ::-1], rot
    for p, tag in [([128], ""), ([32] * 4, "32")]:
        for corr in [False, True]:
            C, R = realize(factor(A, n, p, corr), p)
            yield ("correct" if corr else "plug") + tag, C, R


rows = []
for start in [0, 4096, 8192] if version == "v1" else [16384, 20480, 24576]:
    for n in [160, 256, 512]:
        assert start + n < len(ids) - len(Y)
        X = features(ids[start : start + n])
        for method, C, R in design(X):
            M = C @ R
            common = np.sum((M @ G) * M)
            for bits in [3, 4]:
                Q, err, delta, clip = quantize(W, C, R, bits=bits)
                np.testing.assert_allclose(Q - W, err @ M, rtol=1e-9, atol=1e-11)
                actual = np.sum(((Q - W) @ G) * (Q - W)) / norm
                np.testing.assert_allclose(
                    actual, np.sum((Y @ (Q - W).T) ** 2) / len(Y) / norm, rtol=1e-10
                )
                pred = common * np.sum(delta**2) / 12 / norm
                rows.append(
                    dict(
                        start=start,
                        n=n,
                        bits=bits,
                        method=method,
                        unique=len(set(ids[start : start + n])),
                        mse_rel=actual,
                        common=common,
                        scaled=pred,
                        ratio=actual / pred,
                        clip=clip,
                    )
                )
print(
    json.dumps(
        dict(
            version=version,
            hashes=hashes,
            versions=[
                platform.python_version(),
                np.__version__,
                scipy.__version__,
                tokenizers.__version__,
            ],
            n_tokens=len(ids),
            rows=rows,
        ),
        indent=1,
        allow_nan=False,
    )
)
