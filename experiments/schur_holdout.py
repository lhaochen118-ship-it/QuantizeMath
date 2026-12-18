"""New two-book split. Same decoded payloads, projection shapes without loading full weights."""

import json
import multiprocessing as mp
import sys
from pathlib import Path

import angular_g32 as g
import numpy as np
from angular_real import atomic, digest
from schur_shared import FOLDER, PLAN
from tokenizers import Tokenizer

from qcalib.schur_bank import unpack


def score(mode):
    g.cache = locations[mode]
    path = g.cache / (
        "hold-"
        + digest(tokens.tobytes() + Path(__file__).read_bytes())
        + mode
        + ".json"
    )
    if not path.exists():
        scores = g.flow(tokens, mode, 3)
        scores["moby"] = scores.pop("alice")
        scores["time_machine"] = scores.pop("frank")
        atomic(path, json.dumps(scores, allow_nan=False).encode())
    result = json.loads(path.read_text())
    assert result["sha256"] == expected[mode]
    return result


def main(root, cache, model):
    global locations, tokens, expected
    r = json.loads((FOLDER / f"{model}.json").read_text())
    j = json.loads((FOLDER / f"{model}_shared.json").read_text())
    locations = {"J": cache / j["fingerprint"], "R": cache / r["fingerprint"]}
    expected = {
        "R": next(v["sha256"] for v in r["rows"] if v["mode"] == "R"),
        "J": j["rows"][0]["sha256"],
    }
    sources = [
        Path(__file__),
        PLAN.parent / "HOLDOUT.md",
        Path(g.__file__),
        Path("qcalib/schur_bank.py"),
    ]
    for p in (root / model).iterdir():
        if p.name in ("model.safetensors", "tokenizer.json", "config.json"):
            import hashlib

            with p.open("rb") as f:
                assert (
                    hashlib.file_digest(f, "sha256").hexdigest()
                    + "  "
                    + model
                    + "/"
                    + p.name
                    in (g.OUT / "g32.sha256").read_text().splitlines()
                )
    t = Tokenizer.from_file(str(root / model / "tokenizer.json"))
    batches = []
    for n in (2701, 35):
        p = root / f"hold/{n}.txt"
        assert digest(p.read_bytes()) in sources[1].read_text()
        ids = t.encode(p.read_text(), add_special_tokens=False).ids
        batches.append(np.array(ids[16384:18432], dtype=np.int64).reshape(8, 256))
    tokens = np.vstack(batches)
    g.cfg = json.loads((root / model / "config.json").read_text())
    g.depth = g.cfg["num_hidden_layers"]
    g.unpack = unpack
    g.params = {}
    p = root / model / "model.safetensors"
    with p.open("rb") as f:
        off = 8 + int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(off - 8))
    for name, h in header.items():
        if name == "__metadata__":
            continue
        assert h["dtype"] == "BF16"
        key = name.removeprefix("model.").removesuffix(".weight")
        if name.endswith("_proj.weight"):
            # g.flow uses the original matrix only to infer the concatenation cuts.
            g.params[key] = np.broadcast_to(np.nan, h["shape"])
            continue
        a, b = h["data_offsets"]
        raw = np.memmap(p, dtype="<u2", mode="r", offset=off + a, shape=((b - a) // 2,))
        g.params[key] = (
            (raw.astype("<u4") << 16).view("<f4").reshape(h["shape"]).astype(float)
        )
    with mp.get_context("fork").Pool(2) as pool:
        rows = pool.map(score, ["R", "J"])
    result = dict(
        model=model,
        argv=sys.argv,
        rows=rows,
        sources={str(p): digest(p.read_bytes()) for p in sources},
        tokens=[digest(b.tobytes()) for b in batches],
    )
    atomic(
        FOLDER / f"{model}_holdout.json",
        (json.dumps(result, indent=1, allow_nan=False) + "\n").encode(),
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
