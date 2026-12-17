"""Recreate the tables and the paired win counts. Run from repository root."""

import json
import sys
from pathlib import Path

import numpy as np

from qcalib.rotation_risk import quantize, risk

base = Path("experiments/results/rotation")
z = json.loads((base / "checks.json").read_text())
data = np.load(base / "draws.npz")
passed = wins = ties = 0
maxz = 0.0
for r in z["mc"]:
    X = data[r["key"]]
    assert X.shape == (16000, 2) and np.isfinite(X).all()
    T = np.linalg.cholesky(
        r["rho"] ** np.abs(np.subtract.outer(np.arange(8), np.arange(8)))
    )
    mu = [risk(r["n"], r["parts"], T, k) for k in [True, False]]
    np.testing.assert_allclose(mu, r["exact"])
    se = X.std(0, ddof=1) / np.sqrt(len(X))
    np.testing.assert_allclose(se, r["se"])
    np.testing.assert_allclose(X.mean(0), r["mean"])
    err = abs(X.mean(0) - mu)
    maxz = max(maxz, max(err / se))
    passed += sum(err <= 6 * se + 1e-10)
    if max(r["parts"]) > 1:
        wins += int(X[:, 0].mean() < X[:, 1].mean())
    else:
        ties += int(np.allclose(X[:, 0], X[:, 1], rtol=0, atol=1e-12))
assert (passed, wins, ties) == (32, 12, 4)
print(
    "MC mean checks", passed, "max z", round(maxz, 3), "paired wins", wins, "ties", ties
)
for d, pair in z["hard"].items():
    d = int(d)
    np.testing.assert_allclose(
        pair, [risk(d + 1, [d], correct=c) for c in [True, False]]
    )
    print("n=d+1", d, *[round(x, 5) for x in pair])
for f, methods in [("pilot.json", 8), ("pilot2.json", 5)]:
    o = json.loads((base / f).read_text())
    rows = o["rows"]
    print(f, o["versions"], o["n_tokens"])
    assert (
        len(rows) == 18 * methods
        and np.isfinite(
            [
                list(r[k] for k in ("ratio", "common", "mse_rel", "scaled", "clip"))
                for r in rows
            ]
        ).all()
    )
    keys = sorted(set((r["n"], r["start"], r["bits"]) for r in rows))
    assert len(keys) == 18
    offsets = [0, 4096, 8192] if methods == 8 else [16384, 20480, 24576]
    assert keys == [(n, i, b) for n in [160, 256, 512] for i in offsets for b in [3, 4]]
    assert len(set((r["n"], r["start"], r["bits"], r["method"]) for r in rows)) == len(
        rows
    )
    assert all(
        0 <= r["clip"] <= 1 and abs(r["ratio"] * r["scaled"] - r["mse_rel"]) < 1e-10
        for r in rows
    )

    def vector(m, field="mse_rel"):
        D = {
            (r["n"], r["start"], r["bits"]): r[field] for r in rows if r["method"] == m
        }
        assert sorted(D) == keys
        return np.array([D[k] for k in keys])

    def compare(l, r, field="mse_rel"):
        a, b = vector(l, field), vector(r, field)
        print(
            l,
            r,
            field,
            int(sum(a < b)),
            "/18",
            "gain%",
            round(100 * np.median(1 - a / b), 2),
            "wins by n",
            [int(sum(x)) for x in np.split(a < b, 3)],
        )

    if methods == 8:
        for m in ["plug", "fixed01", "fixed1", "rtn"]:
            compare("correct", m)
        compare("correct32", "plug32")
        compare("correct", "fixed1", "common")
        ref = np.minimum.reduce([vector(m) for m in ["plug", "fixed01", "fixed1"]])
        a = vector("correct")
        print("primary", sum(a < ref), round(100 * np.median(1 - a / ref), 2))
        assert sum(a < vector("plug")) == 18 and sum(a < ref) == 0
    else:
        for l, r in [
            ("plug1", "correct1"),
            ("sym1", "correct1"),
            ("sym1", "fixed1"),
            ("sym1", "had1"),
            ("correct1", "fixed1"),
            ("plug1", "fixed1"),
        ]:
            compare(l, r)
        assert sum(vector("sym1") < vector("correct1")) == 17
W = np.array([[1.0, 0.0]])
R = np.array([[2.0, -1.0], [1.0, 2.0]]) / np.sqrt(5)
assert np.linalg.norm(quantize(W, np.eye(2), R, bits=2)[0] - W) > 0
if "--repo" in sys.argv:
    path = base.parent / "kaggle"
    names = [
        "olmoe",
        "olmoe_seeds",
        "olmoe_fixed",
        "olmoe_fixed_seeds",
        "qwen7b",
        "qwen7b_4bit",
        "qwen7b_fixed",
    ]
    rr = [
        json.loads(l)
        for x in names
        for l in (path / (x + "_results.jsonl")).read_text().splitlines()
        if l.strip()
    ]

    def key(r):
        return (r["model"], r["ncal"], r["bits"], r.get("group"), r.get("seed", 0))

    cv = {key(r): r for r in rr if r["method"] == "cv"}
    fx = [r for r in rr if r["method"] == "fixed"]
    pr = [(r, cv[key(r)]) for r in fx if r["rel"] == 1]
    counts = [sum(a[k] < b[k] for a, b in pr) for k in ["ppl_wikitext2", "ppl_c4"]]
    print("fixed", len(fx), "rel=1 pairs", len(pr), "wins", counts)
    assert (len(fx), len(pr), counts) == (41, 11, [8, 6])
shift = np.load(base / "shift.npz")
rr = json.loads((base / "shift.json").read_text())
assert len(rr) == 8
for r in rr:
    n = int(r["key"].split("_")[0][1:])
    TT = np.linalg.cholesky(
        0.8 ** np.abs(np.subtract.outer(np.arange(16), np.arange(16)))
    )
    assert abs(risk(n, r["parts"], TT) - r["expected"]) < 1e-10
    x = shift[r["key"]][int(len(r["parts"]) > 1)]
    assert x.shape == (2, 8192)
    np.testing.assert_allclose(x.mean(1), r["mean"])
    np.testing.assert_allclose(x.std(1, ddof=1) / np.sqrt(8192), r["se"])
    assert (
        r["gram_err"] < 1e-10
        and abs(x[1].mean() - r["expected"]) < 6 * r["se"][1] + 1e-10
    )
    print(
        "shift",
        r["key"],
        r["parts"],
        "raw vs expected %",
        round(100 * (x[0].mean() / r["expected"] - 1), 2),
        "white z",
        round((x[1].mean() - r["expected"]) / r["se"][1], 3),
    )
