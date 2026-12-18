"""Offline checks of V9–V10. Optional cache argument verifies the physical payloads."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

OUT = Path("experiments/results/angular/schur")
MODELS = {"smol": 30, "qwen": 24}
BOOKS = ("alice", "frank")
EXTRA = ("moby", "time_machine")
KEYS = ("attn", "out", "mlp", "down")


def digest(buf):
    return hashlib.sha256(buf).hexdigest()


def read(name):
    data = json.loads((OUT / (name + ".json")).read_text())
    for p, sha in data.get("sources", {}).items():
        assert digest(Path(p).read_bytes()) == sha, p
    return data


def check(model, depth, cache, auxiliary):
    base = read("../" + model)
    r = read(model)
    j = read(model + "_shared")
    layers = read(model + "_layers")
    assert r["tokens"] == base["tokens"] and j["source"] == r["fingerprint"]
    assert r["reference"] == digest((OUT.parent / f"{model}.json").read_bytes())
    assert len(layers) == depth and len(j["layers"]) == 4 * depth
    groups = [layers[str(i)][k] for i in range(depth) for k in KEYS]
    assert all(t["loss"] + 1e-10 >= t["relaxed_at_J"] for t in j["layers"])
    for group in groups:
        assert sum(group["M"]) == sum(group["U"]) == group["rows"]
        assert group["loss"]["U"] <= min(group["loss"]["C"], group["loss"]["S"]) + 1e-9
    print(
        model,
        "M differs from nominal",
        sum(t["diff"] for t in groups),
        "/",
        sum(t["rows"] for t in groups),
    )
    by = {v["mode"]: v for v in r["rows"]}
    assert set(by) == set("CSRUM")
    by["J"] = j["rows"][0]
    size = by["R"]["bytes"]
    n = (size - 15 * depth * 4) // 15
    assert 15 * (n + depth * 4) == size
    compact = 15 * depth * 4 + n * 117 // 8
    ids = sum(e["ids"] for e in j["layers"])
    shared_min = 15 * depth * 4 + (115 * n + 2 * ids + 7) // 8
    print(model, "bytes regular / compact R / ideal J", size, compact, shared_min)
    streams = {k: (r["fingerprint"] if k != "J" else j["fingerprint"]) for k in by}
    assert all(v["bytes"] == size and v["matrices"] == depth * 7 for v in by.values())
    for v in base["rows"]:
        if v["bits"] == 3:
            assert v["bytes"] == size
            by[v["mode"]] = v
    records = {}

    def add(v, sets):
        for s in sets:
            x = np.array(v[s], float)
            assert x.shape == (8,) and np.isfinite(x).all()
            assert (v["mode"], s) not in records
            records[v["mode"], s] = x

    for v in by.values():
        add(v, BOOKS)
    for v in j["rows"][1:]:
        assert v["sha256"] == by[v["mode"]]["sha256"] and v["bytes"] == size
        add(v, ["wiki"])
    rad = read(model + "_radii")
    assert rad["src"] == r["fingerprint"] and len(rad["rows"]) == 16 * depth
    for rho in (0.25, 0.5, 0.75, 0.99):
        part = [v for v in rad["rows"] if v[2] == rho]
        assert len(set((v[0], v[1]) for v in part)) == 4 * depth
        assert all(0 <= v[4] <= v[3] and v[6] <= v[5] + 1e-12 for v in part)
        print("radius", rho, sum(v[4] for v in part), "/", sum(v[3] for v in part))
    if auxiliary:
        hold = read(model + "_holdout")
        assert len(set(hold["tokens"])) == 2
        for v in hold["rows"]:
            assert v["sha256"] == by[v["mode"]]["sha256"] and v["bytes"] == size
            add(v, EXTRA)
        c = read(model + "_compact")
        assert c["src"] == r["fingerprint"] and c["wiki"] == j["wiki"]
        assert (
            len(c["entries"]) == depth * 4
            and sum(t["size"] for t in c["entries"]) == compact
        )
        for entry, t in zip(c["entries"], groups):
            assert entry["orig"] == t["hash"]["R"]
        for idx, v in enumerate(c["rows"]):
            assert v["sha256"] == c["rows"][0]["sha256"] and v["bytes"] == compact
            add(v, BOOKS if idx == 0 else ["wiki"])
        streams["D"] = c["fingerprint"]
        by["D"] = c["rows"][0]
    if cache:
        from qcalib.compact import convert

        for mode, subdir in streams.items():
            h = hashlib.sha256()
            total = 0
            for i in range(depth):
                for a, key in enumerate(KEYS):
                    pos = i * 4 + a
                    buf = (cache / subdir / f"{i}.{mode}.3.{key}.bin").read_bytes()
                    if mode == "J":
                        sha = j["layers"][pos]["sha"]
                    elif mode == "D":
                        sha = c["entries"][pos]["sha"]
                    else:
                        sha = groups[pos]["hash"][mode]
                    assert digest(buf) == sha
                    if mode == "R" and auxiliary:
                        tiny = convert(buf)
                        assert (
                            digest(tiny) == c["entries"][pos]["rot"]
                            and len(tiny) == c["entries"][pos]["size"]
                        )
                    h.update(buf)
                    total += len(buf)
            assert total == by[mode]["bytes"] and h.hexdigest() == by[mode]["sha256"]
    return records


def report(rows, auxiliary):
    for model, t in rows.items():
        for s in (*BOOKS, "wiki", *EXTRA):
            print(
                model,
                s,
                " ".join(
                    f"{k} {np.exp(x.mean()):.4f}" for (k, v), x in t.items() if s == v
                ),
            )
    panels = [
        ("R", "C", BOOKS),
        ("R", "S", BOOKS),
        ("R", "Tyler2", BOOKS),
        ("R", "raw100", BOOKS),
        ("M", "U", BOOKS),
        ("M", "R", BOOKS),
        ("R", "J", BOOKS),
        ("R", "C", ["wiki"]),
        ("R", "J", ["wiki"]),
    ]
    if auxiliary:
        panels.extend([("R", "D", (*BOOKS, "wiki")), ("R", "J", EXTRA)])
    print(
        "method reference split wins median PPL reduction | sequence wins | positive after every one-sequence deletion"
    )
    if auxiliary:
        paired = [
            (m, s, np.mean(t["R", s] - t["J", s]))
            for m, t in rows.items()
            for s in (*BOOKS, "wiki", *EXTRA)
        ]
        print(
            "Descriptive only, R vs J",
            sum(x < 0 for _, _, x in paired),
            "/",
            len(paired),
            "losses",
            [(m, s, float(np.expm1(x))) for m, s, x in paired if x > 0],
        )
    for m, b, splits in panels:
        delta = np.stack([t[m, s] - t[b, s] for t in rows.values() for s in splits])
        gains = -np.expm1(delta.mean(axis=1))
        stable = ((delta.sum(1)[:, None] - delta) < 0).all(1)
        print(
            m,
            b,
            splits[0],
            f"{sum(gains > 0)}/{len(gains)} {np.median(gains):+.4%}",
            f"{(delta < 0).sum()}/{delta.size}",
            f"{stable.sum()}/{len(stable)}",
        )


def face():
    f = read("face")
    assert len(f["rows"]) == 25 and len(f["circle"]) == 4
    for x in f["rows"]:
        assert x["residual"] < 1e-11 and x["n"] == 130 + 2 * x["d"]
        if x["minimum"] is not None:
            assert x["minimum"] >= 1 / ((x["d"] + np.sqrt(x["d"])) * x["q"]) - 1e-12
        for h, v in zip(f["h"], x["worst"], strict=True):
            assert v <= (2 * (x["d"] - 1) / (x["q"] * 2**h)) ** 2 + 1e-12
    for t in f["circle"]:
        assert np.isclose(t["slope"], np.log2(t["errors"][-1] / t["errors"][-3]) / 4)
        assert t["errors"][-1] < t["floor"]
    print(
        "V10",
        sum(x["n"] for x in f["rows"]) * len(f["h"]),
        max(x["residual"] for x in f["rows"]),
        sum(-2.4 <= x["slope"] <= -1.6 for x in f["circle"]),
        "/4",
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    aux = "--core" not in sys.argv
    cache = (
        Path(sys.argv[1])
        if len(sys.argv) > 1 and not sys.argv[1].startswith("--")
        else None
    )
    face()
    report({m: check(m, d, cache, aux) for m, d in MODELS.items()}, aux)
