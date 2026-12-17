"""All stated V3 to V3.2 paired scores, from JSON only."""

import json
from itertools import product
from pathlib import Path

import numpy as np

base = Path("experiments/results/rotation3")
v3, v31 = [json.loads((base / f"{name}.json").read_text()) for name in ["v3", "v31"]]
print("versions", v3["versions"])
keys = list(product([32768, 49152, 65536], [256, 512], [3, 4], range(6)))


def key(row):
    return tuple(row[k] for k in ["start", "n", "bits", "layer"])


rows = v3["rows"] + v31["rows"]
methods = sorted(set(r["method"] for r in rows))
assert len(v3["rows"]) == 648 and len(v31["rows"]) == 144 and len(methods) == 11
record = {(r["method"], key(r)): r for r in rows}
assert set(record) == set(product(methods, keys))
assert len(v3["logs"]) == 72 and {key(r) for r in v3["logs"]} == set(keys)
for item in v3["logs"]:
    for m, z in item["loss"].items():
        assert np.all(np.diff(z) <= 1e-9)
        np.testing.assert_allclose(z[-1], record[m, key(item)]["ridge"], rtol=1e-9)
for m in ["block16", "full"]:
    for ref in ["fixed1", "matched"]:
        z = np.array([record[m, k]["cert_" + ref] for k in keys])
        np.testing.assert_allclose(
            z[:, 0],
            [record[ref, k]["ridge"] - record[m, k]["ridge"] for k in keys],
            atol=1e-10,
        )
        np.testing.assert_allclose(z[:, 0] / z[:, 1], z[:, 2])
        print(
            "radius",
            m,
            ref,
            "min median max",
            np.round([min(z[:, 2]), np.median(z[:, 2]), max(z[:, 2])], 5),
        )
for c in ["tiny", "wiki"]:
    print("corpus", c)

    def compare(a, b, layer=None):
        kk = [k for k in keys if layer is None or k[-1] == layer]
        ratio = np.array([record[a, k][c] / record[b, k][c] for k in kk])
        print(
            a,
            b,
            "layer",
            layer,
            "wins",
            sum(ratio < 1),
            "/",
            len(kk),
            "median %",
            round(100 * np.median(1 - ratio), 3),
        )

    for a, b in [
        ("fixed1", "fixed01"),
        ("corrected", "fixed1"),
        ("matched", "fixed1"),
        ("block16", "fixed1"),
        ("block16", "matched"),
        ("full", "matched"),
        ("full", "proc"),
        ("block16", "proc16"),
        ("proc16", "matched"),
        ("store16", "fixed1"),
        ("store16", "matched"),
        ("store16", "block16"),
    ]:
        compare(a, b)
    for b in ["matched", "fixed1"]:
        compare("block16", b, 0)
    z = {**v3["nll"][c], **v31["nll"][c]}
    assert len(z) == 15 and all(
        len(a) == 16 and np.isfinite(a).all() for a in z.values()
    )
    print("FP", round(np.exp(np.mean(z["fp"])), 3))
    for bits in ["3", "4"]:
        for method in [
            "fixed1",
            "matched",
            "block16",
            "full",
            "proc16",
            "proc",
            "store16",
        ]:
            y = np.array(z[method + bits])
            d = y - z["matched" + bits]
            print(
                bits,
                method,
                "ppl",
                round(np.exp(y.mean()), 3),
                "vs matched (seq)",
                sum(d < 0),
                "/16",
            )
coverage = json.loads((base / "coverage.json").read_text())
assert len(coverage) == 72
for corpus in ["tiny", "wiki"]:
    dist = {
        (r["start"], r["n"], r["layer"]): (r["hi"] - r["lo"]) / (r["hi"] + r["lo"])
        for r in coverage
        if r["corpus"] == corpus
    }
    for method in ["block16", "full"]:
        for ref in ["fixed1", "matched"]:
            wins = sum(
                dist[k[0], k[1], k[3]] <= record[method, k]["cert_" + ref][2]
                for k in keys
            )
            print("coverage", corpus, method, ref, wins, "/72")
    rng = np.random.default_rng(321)
    bootstrap = rng.integers(16, size=(10000, 16))
    for bits in ["3", "4"]:
        d = (
            np.array(v3["nll"][corpus]["block16" + bits])
            - v3["nll"][corpus]["matched" + bits]
        )
        print(
            "PPL relative gain percent, exploratory paired sequence interval",
            corpus,
            bits,
            np.round(100 * (1 - np.exp(d.mean())), 3),
            np.round(
                np.quantile(100 * (1 - np.exp(d[bootstrap].mean(1))), [0.025, 0.975]), 3
            ),
        )
warm = json.loads((base / "v32.json").read_text())
assert len(warm["rows"]) == 72 and {key(r) for r in warm["rows"]} == set(keys)
for r in warm["rows"]:
    assert len(r["trace"]) == 7 and max(np.diff(r["trace"])) < 1e-9
    np.testing.assert_allclose(
        r["trace"][0], record["proc", key(r)]["ridge"], rtol=1e-9
    )
for c in ["tiny", "wiki"]:
    for m in ["proc", "full", "matched"]:
        g = np.array([1 - r[c] / record[m, key(r)][c] for r in warm["rows"]])
        print("warm", c, m, sum(g > 0), "/72", round(np.median(g) * 100, 3))
    for b in ["3", "4"]:
        a = warm["nll"][c]["warm" + b]
        assert len(a) == 16 and np.isfinite(a).all()
        print(
            "warm PPL",
            c,
            b,
            round(np.exp(np.mean(a)), 3),
            "vs proc",
            round(np.exp(np.mean(v31["nll"][c]["proc" + b])), 3),
        )
print(
    "assumed storage overhead, bits per weight", [(b, 16 * b / 512) for b in [16, 128]]
)
path = base / "v32_initial_trace_original.json"
if path.exists():
    log = json.loads(path.read_text())
    for k in keys:
        np.testing.assert_allclose(
            log["_".join(map(str, k))], record["matched", k]["ridge"], rtol=1e-9
        )
    print("V3.2 historical step zero logging discrepancy audited", len(log))
