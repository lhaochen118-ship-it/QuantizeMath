"""Rebuild all V6 and V7 tables from stored results. Optional local byte audit."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

OUT = Path("experiments/results/angular")
CACHE = Path(sys.argv[1]) if len(sys.argv) > 1 else None


def read(f):
    return json.loads((OUT / (f + ".json")).read_text())


def math_checks():
    d = read("checks")
    a = d["algebra"]
    s = d["simulation"]
    assert len(a["relative_errors"]) == 8 and max(a["relative_errors"]) < 1e-7
    assert a["shell_min"] > 0 and a["taylor_error"] < 1e-7
    assert s["pilot_max_residual"] < 1e-9 and s["fallback"] == 0
    assert len(s["rows"]) == 3
    print("# V6–V7 · audit\n\n## Angular simulation\n")
    print(
        f"{s['m']} draws, n={s['n']}, d=4. Numerical pilot fallbacks {s['fallback']}.\n"
    )
    print(
        "| Partition | predicted | observed | SE | within tolerance |\n|---|---:|---:|---:|---|"
    )
    for x in s["rows"] + [s["score"]]:
        match = abs(x["mean"] - x["target"]) <= 5 * x["se"] + 0.05 * x["target"]
        print(
            f"| {x.get('parts', 'score second moment')} | {x['target']:.6f} | {x['mean']:.6f} | {x['se']:.6f} | {match} |"
        )
        assert match
    x = read("reference")
    assert x["code"]["cases"] == 30 and x["code"]["max_feedback_error"] < 1e-9
    assert max(x["qwen"], x["smol"]) < 1e-10
    p = d["pipeline"]
    assert (
        p["gptq"] == 24 and p["prefix_max"] < 1e-9 and p["gqa_heads_positions"] == 117
    )
    print(
        f"\nDirect GPTQ matches {p['gptq']} symmetric and {x['code']['cases']} asymmetric checks. Maximum G32 feedback discrepancy {x['code']['max_feedback_error']:.3g}. Maximum synthetic single-block NLL discrepancy {max(x['qwen'], x['smol']):.3g}."
    )
    geo = read("bits")["geometry"]
    assert (
        geo["maxerr"] < 1e-7
        and geo["min_lower_ratio"] > (np.cos(3 * np.pi / 8) / np.pi) ** 2
    )
    print("\n## V7 · grid distortion\n")
    print("| K | log2 slope for bits 6–10 | primary |\n|---|---:|---|")
    for r in geo["rows"]:
        slope = np.polyfit(np.arange(6, 11), np.log2(r["max_grid_excess"][-5:]), 1)[0]
        assert abs(slope - r["slope"]) < 1e-10
        primary = r["K"] in (4, 16, 256)
        if primary:
            assert -2.3 <= slope <= -1.7
        print(f"| {r['K']:g} | {slope:.4f} | {primary} |")
    trial = read("bits")["experiment"]
    print(
        f"\nPair trials p={trial['p']}, K={trial['K']:g}, {trial['m']} replicates per n.\n"
    )
    print(
        "| n | total bits | mean | median | 95th percentile | oracle grid |\n|---:|---:|---:|---:|---:|---:|"
    )
    for r in trial["rows"]:
        assert 0 <= r["oracle"] <= r["mean"] + 1e-10
        print(
            f"| {r['n']} | {r['budget']} | {r['mean']:.6f} | {r['median']:.6f} | {r['q95']:.6f} | {r['oracle']:.6f} |"
        )


def pivots():
    data = read("pivot")
    assert len(data["rows"]) == 12
    print("\n## V7.1 · public index\n")
    print(
        "| partition | K | s | address overhead (bits) | slope per extra bit/pivot | maximum algebra error |\n|---|---:|---:|---:|---:|---:|"
    )
    slopes = []
    for row in data["rows"]:
        s = row["rank"]
        assert s == sum(row["parts"]) - len(row["parts"]) and row["err"] < 1e-8
        curve = row["curve"]
        assert [x["h"] for x in curve] == [1, 3, 5, 7, 9]
        overhead = curve[0]["bits"] - s
        assert all(x["bits"] == overhead + s * x["h"] for x in curve)
        if s:
            beta = np.polyfit(
                [x["h"] for x in curve[1:]],
                np.log2([x["median"] for x in curve[1:]]),
                1,
            )[0]
            assert abs(row["slope"] - beta) < 1e-9
            slopes.append(beta)
            label = f"{beta:.4f}"
        else:
            assert max(x["maximum"] for x in curve) < 1e-10
            label = "—"
        print(
            f"| {row['parts']} | {row['K']} | {s} | {overhead} | {label} | {row['err']:.2g} |"
        )
    print(
        f"\nSlope in target range for {sum(-2.5 <= b <= -1.5 for b in slopes)}/{len(slopes)}. Range {min(slopes):.4f} to {max(slopes):.4f}."
    )


def control():
    d = read("control")
    assert d["methods"] == ["pivot", "givens", "refined"] and d["bits"] == [
        32,
        44,
        56,
        68,
    ]
    print("\n## V7.2 · equal rotation-index bits, median excess and paired wins\n")
    print(
        "| knowledge | bits | pivot | Givens | refined | pivot beats Givens | pivot beats refined |\n|---|---:|---:|---:|---:|---:|---:|"
    )
    for tag in ["oracle", "sample"]:
        x = np.asarray(d[tag])
        assert x.shape == (128, 4, 3) and np.isfinite(x).all() and x.min() > -1e-12
        if tag == "oracle":
            assert np.all(x[:, :, 2] <= x[:, :, 1] + 1e-13)
        for i, B in enumerate(d["bits"]):
            a, b, c = x[:, i].T
            print(
                f"| {tag} | {B} | {np.median(a):.6g} | {np.median(b):.6g} | {np.median(c):.6g} | {sum(a < b)}/128 | {sum(a < c)}/128 |"
            )


def finite():
    rows = read("finite")["rows"]
    cells = {(r["layer"], r["bits"], r["method"], r["mode"]): r for r in rows}
    assert len(cells) == len(rows) == 72
    layers = (0, 5, 11, 17, 23, 29)
    for r in rows:
        assert r["size"] == 23 + 4 * 144 + 1536 * 144 * 2 + 1536 * 576 * r["bits"] // 8
        assert r["mse"] > 0 and len(r["sha"]) == 64
        if r["mode"] != "absmax":
            assert r["clipped"] == 0
    print("\n## V7.3 · packed rotations and finite weights\n")
    z = [
        abs(r["mse"] - r["prediction"]) / r["se"] for r in rows if r["mode"] == "dither"
    ]
    print(
        f"Trace within five estimated SE for {sum(a <= 5 for a in z)}/{len(z)}. Largest ratio {max(z):.3f}. No out-of-range codes for either guarded mode.\n"
    )
    print(
        "| bits | bytes/matrix | mode | median pivot MSE | median Givens MSE | pivot wins |\n|---|---:|---|---:|---:|---:|"
    )
    for b in (3, 4):
        for mode in ("dither", "fixed", "absmax"):
            v = np.array(
                [
                    [cells[j, b, m, mode]["mse"] for m in ("pivot", "givens")]
                    for j in layers
                ]
            )
            print(
                f"| {b} | {cells[0, b, 'pivot', mode]['size']} | {mode} | {np.median(v[:, 0]):.6f} | {np.median(v[:, 1]):.6f} | {sum(v[:, 0] < v[:, 1])}/6 |"
            )
    ratio = [
        r["mse"] / cells[r["layer"], r["bits"], r["method"], "absmax"]["mse"]
        for r in rows
        if r["mode"] == "dither"
    ]
    print(
        f"\nGuarded dither costs more MSE than absmax on {sum(x > 1 for x in ratio)}/{len(ratio)}, median ratio {np.median(ratio):.3f}."
    )

    tight = read("tight")
    assert tight["test"] == read("finite")["test"]
    rows = tight["rows"]
    assert (
        len(set((r["layer"], r["bits"], r["method"]) for r in rows)) == len(rows) == 24
    )
    ratios = []
    z = []
    for r in rows:
        key = r["layer"], r["bits"], r["method"]
        old = cells[key + ("dither",)]
        assert (
            r["mode"] == "tight"
            and r["seed"] == old["seed"]
            and r["size"] == old["size"]
            and r["clipped"] == 0
        )
        assert r["prediction"] <= old["prediction"] + 1e-12
        ratios.append(
            [
                r["bits"],
                r["mse"] / old["mse"],
                r["mse"] / cells[key + ("absmax",)]["mse"],
            ]
        )
        z.append(abs(r["mse"] - r["prediction"]) / r["se"])
    print(
        f"\n## V7.4 · coordinate bound\n\nTrace within five estimated SE for {sum(v <= 5 for v in z)}/{len(z)}, maximum ratio {max(z):.3f}."
    )
    print(
        "\n| bits | lower than original guard | median reduction | median ratio to absmax |\n|---|---:|---:|---:|"
    )
    ratios = np.asarray(ratios)
    for b in (3, 4, 0):
        T = ratios[ratios[:, 0] == b] if b else ratios
        print(
            f"| {b or 'both'} | {sum(T[:, 1] < 1)}/{len(T)} | {100 * (1 - np.median(T[:, 1])):.3f}% | {np.median(T[:, 2]):.4f} |"
        )


def verify(row, model, g32, data):
    if not row["bits"]:
        assert row["bytes"] == 0
        return
    layers, d, f, k = (30, 576, 1536, 192) if model == "smol" else (24, 896, 4864, 128)
    b = row["bits"]
    g = 32 if g32 else 128
    size = 0
    for m, h in [(d + 2 * k, d), (d, d), (2 * f, d), (d, f)]:
        size += 15 + m * ((h + g - 1) // g) * (3 if g32 else 2) + m * h * b // 8
    assert size * layers == row["bytes"] and row["matrices"] == layers * 7
    if CACHE:
        sha = hashlib.sha256()
        length = 0
        for i in range(layers):
            for name in ("attn", "out", "mlp", "down"):
                payload = (
                    CACHE / data["fingerprint"] / f"{i}.{row['mode']}.{b}.{name}.bin"
                ).read_bytes()
                sha.update(payload)
                length += len(payload)
        assert sha.hexdigest() == row["sha256"] and length == row["bytes"]


def cells(name, model, keys, extra=False):
    data = read(name)
    g32 = name != "real"
    lookup = {}
    orig = data["rows"]
    assert len(orig) == {"real": 14, "smol": 9, "qwen": 4}[name]
    for r in orig:
        verify(r, model, g32, data)
        lookup[r["mode"], r["bits"]] = r.copy()
    assert len(lookup) == len(orig)
    if extra:
        x = read(name + "_extra")
        assert len(x["rows"]) == 4
        for r in x["rows"]:
            verify(r, model, g32, x)
            key = r["mode"], r["bits"]
            if key in lookup:
                assert lookup[key]["sha256"] == r["sha256"]
                assert not {"alice", "frank"}.intersection(r)
                lookup[key].update(r)
            else:
                lookup[key] = r
    print(f"\n## {name} · {model} · group {32 if g32 else 128}\n")
    print(
        "| method | bits | bytes | "
        + " | ".join(keys)
        + " |\n|---|---:|---:|"
        + "---:|" * len(keys)
    )
    for (m, b), r in sorted(lookup.items(), key=lambda x: (x[0][1], x[0][0])):
        scores = []
        for k in keys:
            if k not in r:
                scores.append("—")
                continue
            assert len(r[k]) == 8 and np.isfinite(r[k]).all()
            scores.append(f"{np.exp(np.mean(r[k])):.4f}")
        print(
            f"| {m} | {b or 'FP'} | {r['bytes'] or '—'} | " + " | ".join(scores) + " |"
        )
    return lookup


def comparison(models, keys, bits, control, method="Tyler2"):
    wins = count = 0
    changes = {}
    for name, tbl in models.items():
        deltas = []
        for b in bits:
            for k in keys:
                x = tbl[method, b]
                y = tbl[control, b]
                assert x["bytes"] == y["bytes"]
                d = np.array(x[k]) - y[k]
                avg = d.mean()
                loo = (d.sum() - d) / (len(d) - 1)
                wins += int(avg < 0)
                count += 1
                deltas.append(avg)
                print(
                    f"| {name} | {k} | {b} | {method} | {control} | {avg:+.6f} | {100 * (-np.expm1(avg)):+.2f}% | {sum(d < 0)}/8 | {sum(loo < 0)}/8 |"
                )
        changes[name] = float(np.mean(deltas))
    return (
        f"{method} vs {control}, {','.join(keys)}, W{'/'.join(map(str, bits))} · {wins}/{count} · "
        + ", ".join(f"{k} {v:+.6f}" for k, v in changes.items())
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    math_checks()
    pivots()
    control()
    finite()
    v6 = {"Smol-G128": cells("real", "smol", ["tiny", "wiki"])}
    models = {
        k: cells(k, k, ["alice", "frank", "wiki"], True) for k in ("smol", "qwen")
    }
    print("\n## Paired differences\n")
    print(
        "Negative ΔNLL favors the first method. Positive reduction favors it. LOO counts negative means after leaving out one sequence at a time. No independence or population confidence claim.\n"
    )
    print(
        "| run | corpus | bits | method | control | ΔNLL | PPL reduction | sequences won | LOO |\n|---|---|---:|---|---|---:|---:|---:|---:|"
    )
    lines = [
        comparison(v6, ["tiny", "wiki"], [3, 4], m)
        for m in ("raw10", "raw100", "raw01", "signCov", "sqrtCov")
    ]
    lines += [comparison(v6, ["tiny", "wiki"], [3], "spike")]
    lines += [
        comparison(models, ["alice", "frank"], [3], m)
        for m in ("raw10", "raw100", "raw01", "signCov")
    ]
    lines += [
        comparison({"smol": models["smol"]}, ["alice", "frank"], [4], m)
        for m in ("raw10", "raw100", "sqrtCov")
    ]
    lines += [comparison(models, ["wiki"], [3], m) for m in ("raw10", "signCov")]
    lines += [comparison(models, ["alice", "frank", "wiki"], [3], "raw10", "signCov")]
    print("\n## Wins and within-model mean ΔNLL\n")
    for line in lines:
        print("- " + line)
