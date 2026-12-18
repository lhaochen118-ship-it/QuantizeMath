"""V15 numerical claims from archived data only."""

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT = Path("experiments/results/angular/schur")


def data(name):
    return json.loads((ROOT / (name + ".json")).read_text())


def theory():
    m = data("moment15")
    for d in [2, 3, 4, 5]:
        rows = [r for r in m["rows"] if r["d"] == d]
        q = np.array([a["q"] for a in rows])
        assert q.tolist() == [8, 16, 32, 64, 128, 256, 512]
        y = np.array([a["blocks"] for a in rows])
        assert y.shape == (7, 64) and np.all(y > 0)
        a = 3 if d <= 3 else 2 * d / (d - 1)
        v = y.mean(1)[2:]
        slope = np.polyfit(np.log(q[2:]), np.log(v), 1)[0]
        s = v * q[2:].astype(float) ** a / (np.log(q[2:]) if d == 3 else 1)
        print(
            "moment",
            d,
            slope,
            s.max() / s.min(),
            abs(slope + a) < 0.45 and s.max() < 3 * s.min(),
        )
    b = data("bank15")
    gaps = []
    for row in b["refine"]:
        a, c = map(np.array, [row["before"], row["after"]])
        assert a.shape == c.shape == (256,) and np.all((a >= c) & (c >= 0))
        gaps.append(np.median(1 - c / a))
    print("refine", sum(x >= 0.10 for x in gaps), min(gaps), max(gaps))
    wins = []
    for row in b["group"]:
        x = np.array(row["cost"])
        assert x.shape == (8, 4) and np.all(x[:, :2] + 1e-15 >= x[:, 2:])
        wins.append(1 - x[:, 3 if row["d"] == 2 else 2].mean() / x[:, 1].mean())
    print("group", sum(x > 0 for x in wins), np.median(wins), min(wins), max(wins))


def fixed():
    rows = data("fixed15")["rows"]
    assert len(rows) == 9
    for row in rows:
        x = np.array(row["rows"])
        assert x.shape == (5, 7, 3) and np.all(np.diff(x[:, :, 1], axis=1) <= 0)
        assert np.all(x[:, :, 0] == np.array([1, 2, 3, 4, 8, 16, 32]))
        slope = np.polyfit(np.log(x[0, 3:, 0]), np.log(x[:, 3:, 1].mean(0)), 1)[0]
        print("fixed", row["d"], row["q"], slope, abs(slope + 2 / (row["d"] - 1)) < 0.5)


def gemv():
    obj = data("real15")
    assert obj["device"] == "Tesla T4"
    for row in obj["rows"]:
        t = np.array(row["ms"])
        assert t.shape == (3, 31) and t.min() > 0 and row["err"] < 1e-4
        a, b, c = np.median(t, axis=1)
        print("GEMV", row["m"], row["d"], a, b, c, a / c, b / c)


def summary(a, b):
    for x in [a, b]:
        assert np.isfinite(x).all() and x.min() >= 0
    print(
        "PPL",
        np.exp(a.mean()),
        np.exp(b.mean()),
        "gain",
        1 - np.exp((a - b).mean()),
        "wins/losses",
        sum(a < b),
        sum(a > b),
    )


def docs():
    values = []
    raw = []
    for key in ["R14", "J"]:
        v = data("docs15_" + key)
        old = data("long14_" + key)
        assert all(v[k] == old[k] for k in ("packed", "sha", "size"))
        y = np.array(v["nll"])
        assert y.shape == (32, 255)
        values.append(y.mean(1))
        raw.append(y)
        if key == "R14":
            sources = v["sources"]
            tokens = v["tokens"]
        assert (
            v["sources"] == sources
            and v["tokens"] == tokens
            and len(set(p[2] for p in sources)) == 32
        )
    a, b = values
    for sl in (slice(127), slice(127, None)):
        summary(raw[0][:, sl].mean(1), raw[1][:, sl].mean(1))
    print("losses", [(i, 100 * np.expm1(a[i] - b[i])) for i in np.where(a > b)[0]])
    for s in (slice(None, 16), slice(16, None), slice(None)):
        summary(a[s], b[s])
    rng = np.random.default_rng(1515)
    delta = b - a
    d = np.mean(
        [rng.choice(g, size=(20000, 16)).mean(1) for g in np.split(delta, 2)], axis=0
    )
    ci = np.quantile(d, [0.025, 0.975])
    print(
        "NLL",
        delta.mean(),
        ci,
        "gain CI",
        1 - np.exp(-ci),
        "sign p",
        binomtest(sum(delta > 0), sum(delta != 0)).pvalue,
    )
    print("remove one min gain", 1 - np.exp(-(delta.sum() - delta.max()) / 31))


def transfer():
    obj = data("transfer15")
    v = {k: np.array(x) for k, x in obj["nll"].items()}
    for k, x in v.items():
        assert x.shape == (32,)
        print(k, np.exp(x.mean()))
    for k in ("J", "C"):
        summary(v["R14"], v[k])
    for mode in ["packed", "dense", "half"]:
        rows = [r for r in obj["generation"] if r["mode"] == mode]
        assert len(rows) == 3 and all(
            len(r["tokens"]) == 33 and r["seconds"] > 0 for r in rows
        )
        rates = [32 / r["seconds"] for r in rows]
        print(mode, rates, np.median(rates), max(r["err"] for r in rows))


def decode():
    eager = data("transfer15")
    graph = data("decode15")
    assert all(eager[k] == graph[k] for k in ("sha", "tok", "wiki", "device", "seed"))
    assert len(graph["generation"]) == 45
    med = {}
    for mode in ["packed", "dense", "half"]:
        speed = []
        for j in (0, 11, 22):
            ref = next(
                r for r in eager["generation"] if r["mode"] == mode and r["prompt"] == j
            )
            rows = [
                r for r in graph["generation"] if r["mode"] == mode and r["prompt"] == j
            ]
            assert sorted(r["rep"] for r in rows) == list(range(5))
            assert all(r["seconds"] > 0 and r["tokens"] == ref["tokens"] for r in rows)
            speed.append([32 / r["seconds"] for r in rows])
        med[mode] = np.median(speed)
        print(mode, med[mode], np.median(speed, axis=1))
    print("packed/half", med["packed"] / med["half"])


if __name__ == "__main__":
    for p, h in data("manifest15")["sha256"].items():
        assert hashlib.sha256(Path(p).read_bytes()).hexdigest() == h, p
    theory()
    fixed()
    gemv()
    transfer()
    decode()
    docs()
