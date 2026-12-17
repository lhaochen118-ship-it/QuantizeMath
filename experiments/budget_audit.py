"""Verify archived records. Pass cache root to verify all stored payloads, too."""

import hashlib
import json
import sys
from itertools import product
from pathlib import Path

import numpy as np

p = Path("experiments/results/budget")
o = json.loads((p / "result.json").read_text())
print(o["versions"])
ms = {"g1": 1, "g2": 2, "compact1": 2, "g5": 5, "compact4": 5, "dense1": 5}
keys = list(product([8192, 32768, 65536], range(6), [3, 4]))
d = {}
for r in o["rows"]:
    k = (r["offset"], r["layer"], r["bits"])
    m = r["method"]
    assert (m, k) not in d and r["size"] == 4 + 32768 * k[-1] + 2048 * ms[m]
    d[m, k] = r
    if len(sys.argv) > 1:
        from qcalib.byte_budget import decode

        z = (Path(sys.argv[1]) / o["fingerprint"] / r["file"]).read_bytes()
        assert len(z) == r["size"] and hashlib.sha256(z).hexdigest() == r["sha"]
        q, codes = decode(z)
        assert np.isfinite(q).all() and abs(codes).max() < 2 ** (k[-1] - 1)
assert set(d) == set(product(ms, keys))
print("payloads", len(d))
for bits in [3, 4]:
    for m in ms:
        size = d[m, (8192, 0, bits)]["size"]
        print(bits, m, size, "bytes", 6 * size, "six matrices")
for corpus in ["Alice", "Frankenstein"]:
    print(corpus)
    for a, b in [
        ("dense1", "g1"),
        ("dense1", "g5"),
        ("compact1", "g2"),
        ("compact4", "g5"),
        ("compact4", "dense1"),
    ]:
        gain = np.array([100 * (1 - d[a, k][corpus] / d[b, k][corpus]) for k in keys])
        assert np.isfinite(gain).all()
        print(
            a,
            b,
            int(sum(gain > 0)),
            "/36 median%",
            round(np.median(gain), 3),
            "by bit",
            [
                (int(sum(gain[i::2] > 0)), float(round(np.median(gain[i::2]), 3)))
                for i in (0, 1)
            ],
        )
    z = o["nll"][corpus]
    for t, x in sorted(z.items()):
        assert len(x) == 8 and np.isfinite(x).all()
        print(t, round(np.exp(np.mean(x)), 3))
    assert len(z) == 13
for a, b in [
    ("dense1", "g1"),
    ("dense1", "g5"),
    ("compact1", "g2"),
    ("compact4", "g5"),
]:
    print(
        "PPL wins",
        a,
        b,
        sum(
            np.mean(z[t + a]) < np.mean(z[t + b])
            for z in o["nll"].values()
            for t in ["3.", "4."]
        ),
        "/4",
    )
s = json.loads((p / "sign.json").read_text())
assert len(s["rows"]) == 36 and {
    (r["offset"], r["layer"], r["bits"]) for r in s["rows"]
} == set(keys)
for r in s["rows"]:
    k = (r["offset"], r["layer"], r["bits"])
    q = d["g5", k]
    assert r["size"] == q["size"]
    if len(sys.argv) > 1:
        from qcalib.sign_rotation import unpack

        path = Path(sys.argv[1]) / o["fingerprint"]
        buf = (path / r["file"]).read_bytes()
        assert hashlib.sha256(buf).hexdigest() == r["sha"]
        assert unpack(buf)[1] == (path / q["file"]).read_bytes()
    d["sign", k] = r
wins = 0
for c in s["nll"]:
    g = np.array([100 * (1 - d["sign", k][c] / d["g5", k][c]) for k in keys])
    print(
        c,
        "sign vs g5",
        sum(g > 0),
        round(np.median(g), 4),
        round(min(g), 4),
        round(max(g), 4),
    )
    for b in ["3.", "4."]:
        a = s["nll"][c][b + "sign"]
        y = o["nll"][c][b + "g5"]
        assert len(a) == 8 and np.isfinite(a).all()
        print(
            b,
            round(np.exp(np.mean(a)), 4),
            round(np.exp(np.mean(y)), 4),
            "seq wins",
            sum(np.array(a) < y),
        )
        wins += int(np.mean(a) < np.mean(y))
print("sign PPL wins", wins, "/4")
