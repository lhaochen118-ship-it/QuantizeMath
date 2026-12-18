"""Audit V8.3 without teacher inputs or checkpoint access."""

import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

ROOT = Path("experiments/results/angular")


def check():
    base = json.loads((ROOT / "qwen.json").read_text())
    record = json.loads((ROOT / "transfer.json").read_text())
    assert record["fingerprint"] == base["fingerprint"]
    assert record["cal"] == base["tokens"]["cal"]
    assert record["test"] not in base["tokens"].values()
    assert record["test"] != json.loads((ROOT / "qwen_extra.json").read_text())["wiki"]
    freeze = Path("ideas/01-minimax-rotation/frame-diversity/FREEZE.md")
    assert record["freeze"] == hashlib.sha256(freeze.read_bytes()).hexdigest()
    keys = list(itertools.product((1, 5, 9, 13, 17, 21), (3, 4)))
    methods = ("plane", "givens")
    modes = ("start", "spread")
    rows = {(r["layer"], r["bits"], r["method"], r["mode"]): r for r in record["rows"]}
    assert len(rows) == len(record["rows"]) == 48
    for (i, b), method, mode in itertools.product(keys, methods, modes):
        r = rows[i, b, method, mode]
        assert (
            np.isfinite(r["mse"])
            and r["mse"] > 0
            and 0 <= r["mean_min_sq"] <= 3 + 1e-10
        )
        assert len(bytes.fromhex(r["sha"])) == 32
        assert r["size"] == 23 + 4 * 224 + 4864 * 224 * 2 + 4864 * 896 * b // 8
        assert r["candidate_sha"] == rows[i, 7 - b, method, mode]["candidate_sha"]
    print("# V8.3 · Qwen2.5-0.5B · up projection, 7 IDs at 32 bits\n")
    print("| Method | Mode | Mean minimum squared distance | W3 bytes | W4 bytes |")
    print("|---|---|---:|---:|---:|")
    for m, a in itertools.product(methods, modes):
        gap = np.mean([rows[i, b, m, a]["mean_min_sq"] for i, b in keys])
        print(
            f"| {m} | {a} | {gap:.6f} | {rows[1, 3, m, a]['size']} | {rows[1, 4, m, a]['size']} |"
        )
    print("\n| Comparison | Bits | Wins | Median held-out MSE reduction |")
    print("|---|---|---:|---:|")
    for m, a, n, c in [
        ("plane", "start", "givens", "start"),
        ("plane", "spread", "plane", "start"),
        ("givens", "spread", "givens", "start"),
        ("plane", "spread", "givens", "spread"),
    ]:
        for bit in (3, 4, "both"):
            vals = np.array(
                [
                    1 - rows[i, b, m, a]["mse"] / rows[i, b, n, c]["mse"]
                    for i, b in keys
                    if bit in (b, "both")
                ]
            )
            print(
                f"| {m} {a} vs {n} {c} | {bit} | {sum(vals > 0)}/{len(vals)} | {np.median(vals):+.3%} |"
            )
    print("\nLayers and bit widths share one checkpoint and one held-out token window.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    check()
