"""Independent code, GQA and bias checks without rerunning any PPL cell."""

import json

import angular_g32 as g
import numpy as np
from angular_ablation import raw01
from scipy.special import expit, logsumexp, softmax

from qcalib.angular import feedback, metric
from qcalib.angular_grid import grid, pack, sample_feedback, unpack
from qcalib.core import gptq


def check_codes(rng):
    cases = 0
    err = 0
    for d, n in ((32, 64), (96, 17), (576, 64)):
        X = rng.normal(size=(n, d))
        W = rng.normal(size=(17, d))
        for mode in ("raw01", "raw10", "raw100", "Tyler2", "sqrtCov"):
            A = metric(X, mode)
            C = raw01(X) if mode == "raw01" else sample_feedback(X, mode, tile=48)
            err = max(err, float(np.max(abs(C - feedback(A)))))
            for bits in (3, 4):
                params = grid(W, bits)
                s, z = params

                def quant(v, t):
                    scale = s[:, t // 32]
                    zero = z[:, t // 32]
                    return (
                        (np.rint(v / scale) + zero).clip(0, 2**bits - 1) - zero
                    ) * scale

                ref = gptq(W, A, quant)
                buf = pack(W, C, bits, params)
                got = unpack(buf)
                np.testing.assert_array_equal(got, ref)
                # Explicit little-endian integer reader for the first row.
                u = int.from_bytes(
                    buf[-W.size * bits // 8 :][: d * bits // 8], "little"
                )
                for j in range(d):
                    code = (u >> (j * bits)) & ((1 << bits) - 1)
                    assert got[0, j] == (code - z[0, j // 32]) * s[0, j // 32]
                cases += 1
    assert err < 1e-9
    return dict(cases=cases, max_feedback_error=err)


def direct(rng, qheads, kheads, theta, eps, bias):
    # One synthetic block with actual head layout, comparing batched flow to
    # a token-by-token complex-valued rotary implementation and explicit KV cache.
    d = 64 * qheads
    g.cfg = dict(rms_norm_eps=eps, rope_theta=theta)
    g.depth = 1
    w = {
        "input_layernorm": rng.uniform(0.5, 1.5, d),
        "post_attention_layernorm": rng.uniform(0.5, 1.5, d),
    }
    for key, names in g.GROUPS.items():
        for j, name in enumerate(names):
            rows = 64 * kheads if key == "attn" and j else 128 if key == "mlp" else d
            cols = 128 if key == "down" else d
            w[name] = rng.normal(size=(rows, cols)) / np.sqrt(cols)
            if bias and key == "attn":
                w[name + ".bias"] = rng.normal(size=rows) / 5
    E = rng.normal(size=(41, d)) / 5
    g.params = {
        "embed_tokens": E,
        "norm": rng.uniform(0.5, 1.5, d),
        **{"layers.0." + k: v for k, v in w.items()},
    }
    ids = rng.integers(0, 41, 13)
    ref = g.flow(ids[None], "fp", 0)["alice"][0]

    def normalize(x, sc):
        return sc * x / np.sqrt(np.dot(x, x) / len(x) + eps)

    keys = []
    values = []
    nll = []
    for t, idx in enumerate(ids[:-1]):
        x = E[idx].copy()
        h = normalize(x, w["input_layernorm"])
        Q, K, V = [
            w[name] @ h + w.get(name + ".bias", 0.0) for name in g.GROUPS["attn"]
        ]
        angles = np.exp(1j * t * theta ** (-np.arange(32) / 32))

        def rope(x):
            y = x.reshape(-1, 64)
            return (y[:, :32] + 1j * y[:, 32:]) * angles

        keys.append(rope(K))
        values.append(V.reshape(-1, 64))
        context = []
        for j, q in enumerate(rope(Q)):
            p = j // (qheads // kheads)
            prob = softmax([np.vdot(q, k[p]).real / 8 for k in keys])
            context.extend(sum(z * v[p] for z, v in zip(prob, values)))
        x += w["self_attn.o_proj"] @ np.asarray(context)
        h = normalize(x, w["post_attention_layernorm"])
        act = w["mlp.gate_proj"] @ h
        x += w["mlp.down_proj"] @ (act * expit(act) * (w["mlp.up_proj"] @ h))
        logits = E @ normalize(x, g.params["norm"])
        nll.append(logsumexp(logits) - logits[ids[t + 1]])
    err = abs(ref - np.mean(nll))
    assert err < 1e-10
    return float(err)


if __name__ == "__main__":
    seed = 8122026
    rng = np.random.default_rng(seed)
    result = dict(
        seed=seed,
        code=check_codes(rng),
        smol=direct(rng, 9, 3, 100000.0, 1e-5, False),
        qwen=direct(rng, 14, 2, 1000000.0, 1e-6, True),
    )
    (g.OUT / "reference.json").write_text(
        json.dumps(result, indent=1, allow_nan=False) + "\n"
    )
