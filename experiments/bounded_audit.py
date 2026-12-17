"""Verify frozen endpoints from stored data. No checkpoint or network needed."""

import json
from pathlib import Path

import numpy as np

ROOT = Path("experiments/results")
OUT = ROOT / "bounded"


def read(name):
    return json.loads((OUT / name).read_text())


def paired(new, old):
    gains = 100 * (1 - np.array(new) / np.array(old))
    return f"{sum(gains > 1e-9)}/{len(gains)} ({sum(abs(gains) <= 1e-9)} ties) {np.median(gains):+.3f}%"


def ridge_ok(x):
    return abs(x["mean"] - x["target"]) <= 5 * x["se"] + 0.05 * x["target"]


def theory():
    a = read("checks.json")
    b = read("tail.json")
    d = a["deterministic"]
    assert d["cases"] == 508 and d["max_gap"] < 1e-8 and d["rank2_error"] < 1e-8
    assert d["t1_rel"] < 0.002 and d["outside"] > 0
    assert (
        b["stress"]["cases"] == 1016
        and max(v for k, v in b["stress"].items() if k != "cases") < 1e-8
    )
    rows = a["bayes"]["rows"]
    assert len(rows) == 6
    z = [
        abs(x["mean"]) / x["se"]
        for r in rows
        for x in [r["excess"], r["tower"], *r["moments"]]
    ]
    assert max(z) < 5
    print(
        f"Action/vertices {d['cases']} OK, projection/RTN {b['stress']['cases']} OK. Bayes {len(rows)} OK, max |z| {max(z):.3f}."
    )
    rows = a["ridge"]["rows"]
    assert len(rows) == 6
    print("Ridge original", sum(map(ridge_ok, rows)), "/", len(rows))
    for r, n in [(rows[-1], a["ridge"]["n"]), (b["ridge"], b["ridge"]["n"])]:
        print(
            f"h=4 anisotropic n={n} mean {r['mean']:.5f} SE {r['se']:.5f} vs {r['target']:.5f} pass={ridge_ok(r)}"
        )
    assert (
        ridge_ok(r)
        and abs(r["mean"] - r["target"]) < abs(rows[-1]["mean"] - r["target"]) / 2
    )


def real():
    x = np.genfromtxt(OUT / "real.csv", delimiter=",", names=True)
    assert len(x) == 72 and np.isfinite(x.view(float)).all()
    assert len(set(zip(x["layer"], x["rel"], x["K"], x["bits"]))) == 72
    mask = x["bits"] == 0
    assert np.all(x["gap"][mask] <= 1e-8 * x["trace"][mask])
    print(
        f"Proxy certified {sum(mask)}/{sum(mask)}. Finite positive worst gap {sum(x['gap'][~mask] > 1e-8 * x['trace'][~mask])}/{sum(~mask)}."
    )
    low = min(x["alice_cond"].min(), x["frank_cond"].min())
    assert low > 1.02 * (1 + 256 / 0.01)
    print(f"Minimum test condition {low:.1f}, outside even 1.02 * (1 + 256/0.01).")
    print("V5     rel   K   method     Alice | Frankenstein   (positive = lower loss)")
    for rel in (1, 0.01):
        for K in (4, 16):
            for tag in ("proxy", "finite", "cal-gate"):
                y = x[(x["rel"] == rel) & (x["K"] == K) & (mask == (tag == "proxy"))]
                assert len(y) == (6 if tag == "proxy" else 12)

                def compare(k):
                    old = y[k + "_before"]
                    new = y[k + "_after"]
                    if tag == "cal-gate":
                        new = np.where(y["cal_after"] < y["cal_before"], new, old)
                    return paired(new, old)

                print(
                    f"       {rel:4} {K:3} {tag:10} {compare('alice')} | {compare('frank')}"
                )


def grid():
    data = read("grid.json")
    v4 = json.loads((ROOT / "budget/sign.json").read_text())
    base = {(r["layer"], r["bits"]): r for r in v4["rows"] if r["offset"] == 8192}
    tbl = {(r["layer"], r["bits"], r["mode"]): r for r in data["rows"]}
    assert len(base) == 12 and len(tbl) == len(data["rows"]) == 48
    print("V5.1  MSE wins, ties, median reduction. PPL wins in the final column.")
    for m in ("strong", "nominal", "endpoints", "robust"):
        cells = [tbl[i, b, m] for i, b in base]
        assert all(r["size"] == base[r["layer"], r["bits"]]["size"] for r in cells)
        certified = sum(max(r["gap"]) <= 1e-9 for r in cells)
        if m == "robust":
            assert certified == 12
        print(
            f"{m}   changed {sum(r['changed'] for r in cells)}/12288   aggregate certificates {certified}/12"
        )
        for ref in (
            ["sign", "strong", "nominal", "endpoints"] if m == "robust" else ["sign"]
        ):
            stats = []
            wins = 0
            for k, c in (("alice", "Alice"), ("frank", "Frankenstein")):
                old = [
                    base[i, b][c] if ref == "sign" else tbl[i, b, ref][k]
                    for i, b in base
                ]
                stats.append(paired([r[k] for r in cells], old))
                for b in (3, 4):
                    a = data["nll"][f"{b}.{m}"][k]
                    z = (
                        v4["nll"][c][f"{b}.sign"]
                        if ref == "sign"
                        else data["nll"][f"{b}.{ref}"][k]
                    )
                    assert len(a) == len(z) == 8 and np.isfinite(a + z).all()
                    wins += int(np.mean(a) < np.mean(z))
            print(f" vs {ref:10} {' | '.join(stats)} | {wins}/4")
    for k in ("alice", "frank"):
        for b in (3, 4):
            print(
                k,
                b,
                "PPL sign/strong/nominal/endpoints/robust",
                *[
                    f"{np.exp(np.mean(x)):.4f}"
                    for x in [
                        v4["nll"]["Alice" if k == "alice" else "Frankenstein"][
                            f"{b}.sign"
                        ]
                    ]
                    + [
                        data["nll"][f"{b}.{m}"][k]
                        for m in ("strong", "nominal", "endpoints", "robust")
                    ]
                ],
            )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    theory()
    real()
    grid()
