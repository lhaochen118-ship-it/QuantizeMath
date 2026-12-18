"""V14 claims from archived results. Does not run inference."""

import hashlib
import json
from pathlib import Path

import numpy as np

folder = Path("experiments/results/angular/schur")


def read(name):
    return json.loads((folder / (name + ".json")).read_text())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def dimension():
    data = read("dim")
    assert data["seed"] == 1337
    rows = data["rows"]
    assert len(rows) == 15 and {(a["d"], a["q"]) for a in rows} == {
        (d, q) for d in (3, 4, 5) for q in (4, 8, 16, 32, 64)
    }
    worst = []
    for a in rows:
        d, q = a["d"], a["q"]
        rho = q ** (-d / (d - 1))
        eps = rho / (4 * d)
        assert (
            a["sigma"] >= eps / (2 * np.sqrt(d))
            and (2 * eps) ** (d - 1) * (np.sqrt(d) * q) ** d < 1
        )
        assert a["witness"] >= (eps / (4 * d)) ** 2
        assert len(a["err"]) == 64 and np.all(np.array(a["err"]) >= 0)
        worst.append(max(a["err"]) / rho)
    print("dimension", max(worst), sum(x <= 10 for x in worst))


def gpu():
    times = {}
    for name in ["graph", "plane", "tile", "fused"]:
        data = read(name)
        rows = data["rows"]
        assert data["device"] == "Tesla T4"
        assert data["seed"] == (1401 if name == "fused" else 1337)
        dims = [(r["m"], r["d"]) for r in rows]
        if name == "graph":
            shapes = dims
        assert dims == ([(2048, 1536), (17920, 1536)] if name == "fused" else shapes)
        assert max(r["err"] for r in rows) < 1e-4
        ms = np.array([r["ms"] for r in rows])
        assert ms.shape == (len(rows), 3 if name in ("graph", "fused") else 2, 31)
        assert np.all(np.isfinite(ms) & (ms > 0))
        times[name] = np.median(ms, axis=2).T
    for a, b in [("graph", "plane"), ("plane", "tile"), ("graph", "tile")]:
        ratios = times[a][0] / times[b][0]
        print(
            a,
            b,
            ratios,
            np.median(ratios),
            sum(ratios > 1),
            "vs dense",
            times["graph"][1] / times[b][0],
        )
    x, d, p = times["fused"]
    print("fused us", x * 1000, d * 1000, p * 1000, "vs dense,plane", d / x, p / x)


def size():
    base = {a["mode"]: a["sha"] for a in read("full")["rows"]}
    sizes = {}
    for row in read("window14")["rows"]:
        mode = row["mode"]
        assert row["src"] == base[mode[0]]
        if len(mode) == 1:
            assert row["expanded"] == row["src"]
        assert [(i, k) for i, k, *_ in row["items"]] == [
            (i, k) for i in range(28) for k in ("attn", "out", "mlp", "down")
        ]
        for i, k, n, lo, w in row["items"]:
            m, d, c = {
                "attn": (2048, 1536, 3),
                "mlp": (17920, 1536, 2),
                "out": (1536, 1536, 1),
                "down": (1536, 8960, 1),
            }[k]
            groups = m * d // 32
            id_count = c * d // 32 if mode[0] == "J" else groups
            assert n == 18 + ((99 + w) * groups + 2 * id_count) // 8
        sizes[mode] = sum(x[2] for x in row["items"])
    print("window", sizes, sizes["R14"] / sizes["J"])


def ppl():
    keys = set()
    base = {a["mode"]: a["sha"] for a in read("full")["rows"]}
    for mode in ["J", "R14", "R", "fp"]:
        data = read("long14_" + mode)
        assert (
            data["mode"] == mode and data["sha"] == base["R" if mode == "R14" else mode]
        )
        keys.add((data["key"], data["tokens"]))
        nll = np.array(data["nll"])
        assert nll.shape == (3, 1023) and np.isfinite(nll).all() and nll.min() >= 0
        assert data["size"] == dict(fp=0, R=614155920, J=588570136, R14=588566160)[mode]
        if mode == "J":
            baseline = nll
        print(mode, data["size"], np.exp(nll.mean(1)), np.exp(nll.mean()))
        if mode == "R14":
            diff = baseline - nll
            blocks = np.add.reduceat(
                diff, [0, 127, 255, 383, 511, 639, 767, 895], axis=1
            )
            print(
                "block wins",
                (blocks > 0).sum(1),
                "wiki",
                blocks[-1],
                "remaining min",
                diff.sum(1) - blocks.max(1),
            )
        for sl in [slice(None), slice(511), slice(511, None)]:
            gain = 1 - np.exp((nll - baseline)[:, sl].mean(1))
            print(gain, np.median(gain), 1 - np.exp((nll - baseline)[:, sl].mean()))
    assert len(keys) == 1


if __name__ == "__main__":
    for p, h in read("v14_manifest")["sha256"].items():
        assert sha(p) == h, p
    dimension()
    size()
    gpu()
    ppl()
