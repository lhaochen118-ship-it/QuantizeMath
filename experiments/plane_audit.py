"""Summarize V8 without running a model or recalculating older quantizers."""

import json
from pathlib import Path

import numpy as np

ROOT = Path("experiments/results/angular")


def read(name):
    return json.loads((ROOT / (name + ".json")).read_text())


def report():
    data = read("plane")
    control = read("control")
    t = data["theory"]
    checks = t["checks"]
    assert t["bits"] == control["bits"] and t["seed"] == control["seed"]
    assert checks["err"] < 1e-8 and checks["outside_gap"] > 0 and checks["cases"] == 384
    print("# V8 · Stored measurements\n")
    print(
        f"Algebra {checks['cases']} checks, largest discrepancy {checks['err']:.4g}, K=64 counterexample gap {checks['outside_gap']:.5f}."
    )
    print("\n## Same logical index length\n")
    print("Strict win tolerance 1e-13. Medians are normalized excess.\n")
    print(
        "| Proxy | Bits | Plane | V7 pivot | Refined Givens | Wins vs pivot | Wins vs refined | Ties vs refined |\n|---|---:|---:|---:|---:|---:|---:|---:|"
    )
    for k in ("oracle", "sample"):
        scores = np.array(t[k])
        assert (
            scores.shape == (128, 4)
            and np.isfinite(scores).all()
            and scores.min() > -1e-10
        )
        for j, b in enumerate(t["bits"]):
            ref = np.array(control[k])[:, j, :]
            y = scores[:, j]
            base, g = ref[:, 0], ref[:, 2]
            print(
                f"| {k} | {b} | {np.median(y):.6g} | {np.median(base):.6g} | {np.median(g):.6g} | {sum(y < base - 1e-13)}/128 | {sum(y < g - 1e-13)}/128 | {sum(abs(y - g) <= 1e-13)}/128 |"
            )
    print("\n## Decoded weights\n")
    print(
        "Positive percentages mean lower relative MSE. Layers 0, 5, 11, 17, 23, 29. Each median is computed on paired reductions.\n"
    )
    print(
        "| Mode | Bits | Bytes | Wins vs pivot | Median vs pivot | Wins vs refined | Median vs refined |\n|---|---:|---:|---:|---:|---:|---:|"
    )
    old = read("finite")["rows"] + read("tight")["rows"]
    table = {
        (r["method"], r["mode"], r["layer"], r["bits"]): r for r in old + data["rows"]
    }
    assert len(table) == len(old) + len(data["rows"]) and len(data["rows"]) == 48
    z = []
    for tag, mode in [
        ("plane", "dither"),
        ("plane", "tight"),
        ("plane", "absmax"),
        ("selected", "absmax"),
    ]:
        for b in (3, 4):
            pairs = []
            sizes = set()
            for i in (0, 5, 11, 17, 23, 29):
                a, p, g = [table[m, mode, i, b] for m in [tag, "pivot", "givens"]]
                sizes.update([a["size"], p["size"], g["size"]])
                pairs.append([a["mse"], p["mse"], g["mse"]])
                if mode != "absmax":
                    assert a["clip"] == 0
                    z.append(abs(a["mse"] - a["pred"]) / a["se"])
            assert len(sizes) == 1
            a, p, g = np.array(pairs).T
            print(
                f"| {tag} {mode} | {b} | {sizes.pop()} | {sum(a < p)}/6 | {100 * np.median(1 - a / p):+.3f}% | {sum(a < g)}/6 | {100 * np.median(1 - a / g):+.3f}% |"
            )
    print(
        f"\nGuarded trace {sum(v < 5 for v in z)}/{len(z)} within 5 SE. Maximum ratio {max(z):.3f}."
    )

    trial = read("search")["rows"]
    assert len(trial) == 36
    ordered = {(r["method"], r["layer"], r["bits"]): r for r in trial}
    print("\n## V8.1 · seven finite candidates on six other layers\n")
    print(
        "| Method | Average distinct IDs | Bits | Plane wins | Median reduction of plane vs method |\n|---|---:|---|---:|---:|"
    )
    assert min(r["distinct"] for r in trial if r["method"] == "plane") == 7
    print("| plane | 7.000 | both | reference | — |")
    for name in ("plane", "givens", "haar"):
        diff = []
        for b in (3, 4):
            paired = []
            for j in (1, 6, 12, 18, 24, 28):
                a = ordered["plane", j, b]
                c = ordered[name, j, b]
                assert a["size"] == c["size"] == table["pivot", "absmax", 0, b]["size"]
                assert sum(c["hits"]) == 144 and len(c["hits"]) == 7
                paired.append(100 * (1 - a["mse"] / c["mse"]))
            diff.append(paired)
        for bits, v in zip(("3", "4", "both"), diff + [sum(diff, [])]):
            if name == "plane":
                continue
            ids = np.mean([r["distinct"] for r in trial if r["method"] == name])
            print(
                f"| {name} | {ids:.3f} | {bits} | {sum(x > 0 for x in v)}/{len(v)} | {np.median(v):+.3f}% |"
            )

    joint = read("joint")
    assert joint["test"] == read("search")["test"]
    tt = {(r["layer"], r["bits"], r["method"]): r for r in joint["rows"]}
    assert len(tt) == len(joint["rows"]) == 24
    for (i, b, m), r in tt.items():
        assert len(r["history"]) == 3 and np.max(np.diff(r["history"])) <= 1e-9
        assert r["size"] == ordered[m, i, b]["size"]
        if m == "plane":
            assert (
                r["sha_before"] == ordered[m, i, b]["sha"]
                and r["start"] == ordered[m, i, b]["mse"]
            )
    print("\n## V8.2 · distinct indices and full calibration objective\n")
    print(
        f"Non-increasing objective in {len(tt)}/{len(tt)}. Changed {sum(r['changed'] for r in tt.values())}/{144 * len(tt)} group choices.\n"
    )
    print(
        "| Method | Baseline | Bits | Wins | Median reduction |\n|---|---|---:|---:|---:|"
    )
    for m, k, z in [
        ("plane", "plane", "start"),
        ("givens", "givens", "start"),
        ("plane", "givens", "start"),
        ("plane", "givens", "mse"),
    ]:
        own = "start" if m != k and z == "start" else "mse"
        for b in (3, 4, 0):
            red = [
                100 * (1 - v[own] / tt[i, t, k][z])
                for (i, t, n), v in tt.items()
                if m == n and (not b or t == b)
            ]
            print(
                f"| {m} {own} | {k} {z} | {b or 'both'} | {sum(v > 0 for v in red)}/{len(red)} | {np.median(red):+.3f}% |"
            )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    report()
