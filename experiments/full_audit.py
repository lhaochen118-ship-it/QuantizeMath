"""Check V13 raw outputs without running the benchmarks."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

folder = Path(__file__).parent / "results/angular/schur"


def read(name):
    return json.loads((folder / (name + ".json")).read_text())


def theory():
    rows = read("phase")["rows"]
    assert {(r["q"], r["p"]) for r in rows} == {
        (q, p) for q in (1, 2, 3, 5, 8, 13, 21) for p in (0.5, 0.25, 0.0625)
    }
    for r in rows:
        p = r["p"]
        v = 4 * p * (1 - p) * np.sin(np.arctan(1 / (2 * r["q"] - 1)) / 4) ** 2
        risk = 2 * v / (1 + np.sqrt(1 - v))
        assert abs(r["witness"] - risk) < 1e-11 and abs(r["theory"] - risk) < 1e-11
        assert (
            len(r["grid"]) == 257
            and min(r["grid"]) >= -1e-11
            and max(r["grid"]) <= risk + 1e-11
        )
    q, g, y = np.array(read("box")["rows"]).T
    np.testing.assert_array_equal(q, np.arange(2, 49))
    np.testing.assert_allclose(y, 4 * np.sin(g / 8) ** 2, rtol=1e-10)
    assert np.all((y * q**4 >= 1 / 64) & (y * q**4 <= 32**2))
    mask = q >= 12
    print("slope", np.polyfit(np.log(q[mask]), np.log(y[mask]), 1)[0], y[-1])


def certificates():
    data = read("list")
    assert len(data) == 15 and {(x["q"], x["r"]) for x in data} == {
        (q, r) for q in [8, 16, 32, 64, 128] for r in [2, 4, 8]
    }
    for row in data:
        q, r, seq = row["q"], row["r"], row["shifts"]
        n = q * q
        assert r * row["max_bad"] < len(seq) <= np.ceil(4 * r * np.log2(n)) + 1
        assert all(0 <= s < n for s in seq)
        assert np.isclose(row["bound"], row["threshold"] + np.pi / (4 * n))
        assert row["bound"] * n <= 16 * r + 2
        grid = np.arange(n) * np.pi / (2 * n)
        ar = np.arange(q + 1)
        rays = np.unique(np.arctan2(ar[:, None], ar[None, :]))
        j = rays.searchsorted(grid, side="right")
        bad = np.minimum(grid - rays[j - 1], rays[j] - grid) > row["threshold"]
        assert sum(np.roll(bad, -s).astype(int) for s in seq).max() == row["max_bad"]
    print(
        "certificate lengths",
        [len(x["shifts"]) for x in data],
        data[-1]["bound"] * 128**2,
    )


def gpu():
    shapes = [
        (896, 896),
        (4864, 896),
        (896, 4864),
        (1536, 1536),
        (8960, 1536),
        (1536, 8960),
    ]
    for name, n, k in [("gpu", 51, 2), ("graph", 31, 3), ("word", 31, 2)]:
        data = read(name)
        assert data["device"] == "Tesla T4" and data["seed"] == 1337
        rows = data["rows"]
        assert [(r["m"], r["d"]) for r in rows] == shapes
        times = np.array([r["ms"] for r in rows])
        assert times.shape == (6, k, n) and np.all(np.isfinite(times) & (times > 0))
        err = max(r["err"] for r in rows)
        assert err < 1e-4
        med = np.median(times, axis=2)
        if name != "word":
            dense = med[:, 1]
            graph = med[:, 0]
        else:
            print("graph/word", graph / med[:, 0])
        ratio = dense / med[:, 0]
        print(name, err, ratio, np.median(ratio), np.sum(ratio > 1))
        print("p90", np.percentile(times[:, 0], 90, axis=1))


def model(cache=None):
    rows = read("full")["rows"]
    assert [r["mode"] for r in rows] == ["fp", "R", "J"]
    assert rows[1]["size"] == rows[2]["size"] > 0
    if cache:
        for r in rows[1:]:
            h = hashlib.sha256()
            for i in range(28):
                for key in ("attn", "out", "mlp", "down"):
                    h.update((Path(cache) / f"{r['mode']}{i}.{key}").read_bytes())
            assert h.hexdigest() == r["sha"]
    nll = np.array([r["nll"] for r in rows]).reshape(3, 3, 4)
    assert np.all(np.isfinite(nll) & (nll > 0))
    ppl = np.exp(nll.mean(axis=2))
    print(
        "PPL",
        ppl,
        "pooled",
        np.exp(nll.mean(axis=(1, 2))),
        "gain",
        1 - ppl[1] / ppl[2],
        "wins",
        (nll[1] < nll[2]).sum(axis=1),
        rows[1]["size"],
    )
    gen = read("generation")
    for path, sha in gen["sources"].items():
        if Path(path).is_absolute():
            path = "experiments/" + Path(path).name
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == sha
    assert len({r["bytes"] for r in gen["rows"]}) == 1
    for mode in "RJ":
        sub = [r for r in gen["rows"] if r["mode"] == mode]
        assert [r["source"] for r in sub] == [0, 4, 8]
        for r in sub:
            assert len(r["prompt"]) == 8 and len(r["tokens"]) == 13
            assert r["relative_logits_error"] < 1e-3 and r["prefill_seconds"] > 0
            assert np.isclose(12 / r["decode_seconds"], r["tokens_per_second"])
        print(
            mode,
            np.median([r["tokens_per_second"] for r in sub]),
            sub[0]["bytes"],
            sub[0]["relative_logits_error"],
        )


if __name__ == "__main__":
    for name, expected in read("v13_manifest")["sha256"].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == expected, name
    certificates()
    theory()
    gpu()
    model(*sys.argv[1:])
