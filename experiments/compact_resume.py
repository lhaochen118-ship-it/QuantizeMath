"""Recover only missing V9.3 scores with shape-only FP projections and one worker."""

import hashlib
import json
import sys
from pathlib import Path

import compact_compare as cp
import numpy as np
from tokenizers import Tokenizer


def light_data(root, model):
    hashes = (cp.j.OUT / "g32.sha256").read_text().splitlines()
    for spec in hashes:
        sha, name = spec.split()
        if name.split("/")[0] in ("new", model):
            with (root / name).open("rb") as f:
                assert hashlib.file_digest(f, "sha256").hexdigest() == sha
    tokens = {}
    tok = Tokenizer.from_file(str(root / model / "tokenizer.json"))
    for name, n, start, length in [
        ("cal", 1342, 32768, 512),
        ("alice", 11, 24576, 1024),
        ("frank", 84, 24576, 1024),
    ]:
        ids = tok.encode(
            (root / f"new/{n}.txt").read_text(), add_special_tokens=False
        ).ids
        tokens[name] = np.asarray(ids[start : start + length], dtype=np.int64).reshape(
            -1, 128
        )
    params = {}
    for name, h in cp.j.meta.items():
        if name == "__metadata__":
            continue
        assert h["dtype"] == "BF16"
        key = name.removeprefix("model.").removesuffix(".weight")
        if name.endswith("_proj.weight"):
            params[key] = np.broadcast_to(np.nan, h["shape"])
            continue
        a, b = h["data_offsets"]
        raw = np.memmap(
            cp.j.model_file,
            mode="r",
            offset=cp.j.start + a,
            dtype="<u2",
            shape=((b - a) // 2,),
        )
        params[key] = (
            (raw.astype("<u4") << 16).view("<f4").reshape(h["shape"]).astype(float)
        )
    return params, tokens, json.loads((root / model / "config.json").read_text())


class Serial:
    def get_context(self, method):
        return self

    def Pool(self, n):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def map(self, fn, keys):
        return [fn(k) for k in keys]


if __name__ == "__main__":
    root, cache, model, lib, stage = sys.argv[1:]
    assert stage == "score"
    cp.mp = Serial()
    cp.g.data = light_data
    cp.run(Path(root), Path(cache), model, Path(lib), stage)
    p = cp.j.FOLDER / f"{model}_compact.json"
    data = json.loads(p.read_text())
    data["sources"][__file__.split("/repo/")[-1]] = cp.digest(
        Path(__file__).read_bytes()
    )
    data["encode_argv"][0] = "experiments/compact_compare.py"
    data["recovery"] = (
        "Reuse completed books scores after exit 137. Serial WikiText, same payload and logits computation."
    )
    cp.atomic(p, (json.dumps(data, indent=1, allow_nan=False) + "\n").encode())
