"""Reuse stored candidates to isolate radius effects without evaluating any language model."""

import json
import sys
from pathlib import Path

import numpy as np
import schur_shared as j
from angular_real import atomic, digest

from qcalib.angular_grid import effective_rows
from qcalib.schur_bank import robust, unpack

PLAN = j.BASE / "row-regret" / "SENSITIVITY.md"


def run(root, cache, model):
    manifest = json.loads((j.FOLDER / f"{model}.json").read_text())
    folder = cache / manifest["fingerprint"]
    layers = json.loads((j.FOLDER / f"{model}_layers.json").read_text())
    j.model_file = root / model / "model.safetensors"
    with j.model_file.open("rb") as f:
        j.start = 8 + int.from_bytes(f.read(8), "little")
        j.meta = json.loads(f.read(j.start - 8))
    results = []
    for i in range(len(layers)):
        with np.load(folder / f"{i}.npz") as inp:
            for key, names in j.GROUPS.items():
                W = np.vstack([j.matrix(i, n) for n in names])[::16].copy()
                Z, rel = effective_rows(inp[key], "Tyler2")

                def err(k):
                    buf = (folder / f"{i}.{k}.3.{key}.bin").read_bytes()
                    assert digest(buf) == layers[str(i)][key]["hash"][k]
                    return unpack(buf)[::16] - W

                E = np.stack([err(k) for k in "CSR"], axis=1)
                proj = E.reshape(-1, E.shape[2]) @ Z.T
                V = proj.reshape(len(W), 3, -1)
                G = V @ V.transpose(0, 2, 1) + rel * (E @ E.transpose(0, 2, 1))
                nominal = np.diagonal(G, axis1=1, axis2=2).argmin(1)
                for rho in (0.25, 0.5, 0.75, 0.99):
                    risk = robust(G, rho)
                    best = risk.argmin(1)
                    if rho == 0.25:
                        np.testing.assert_allclose(
                            err("M"), E[np.arange(len(W)), best], atol=1e-13
                        )
                    old = risk[np.arange(len(W)), nominal].sum()
                    new = risk.min(1).sum()
                    assert new <= old + 1e-12
                    results.append(
                        [
                            i,
                            key,
                            rho,
                            len(W),
                            int((nominal != best).sum()),
                            float(old),
                            float(new),
                        ]
                    )
    out = dict(
        model=model,
        src=folder.name,
        argv=sys.argv,
        sources={str(p): digest(p.read_bytes()) for p in (PLAN, Path(__file__))},
        columns=[
            "layer",
            "key",
            "rho",
            "rows",
            "changed",
            "nominal_regret",
            "optimal_regret",
        ],
        rows=results,
    )
    atomic(
        j.FOLDER / f"{model}_radii.json",
        (json.dumps(out, allow_nan=False) + "\n").encode(),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
