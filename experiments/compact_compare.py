"""V9.3. Use the archived R scores only after a lossless payload conversion."""

import hashlib
import json
import multiprocessing as mp
import sys
from pathlib import Path

import angular_g32 as g
import numpy as np
import pyarrow.parquet as pq
import schur_shared as j
from angular_real import atomic, digest
from tokenizers import Tokenizer

from qcalib.angular_grid import effective_rows
from qcalib.compact import convert, encode, kernel, unpack


def work(i):
    for k, names in j.GROUPS.items():
        path = g.path(i, "D", 3, k)
        log = path.with_suffix(".json")
        if log.exists():
            assert digest(path.read_bytes()) == json.loads(log.read_text())["sha"]
            continue
        W = np.vstack([j.matrix(i, n) for n in names])
        with np.load(j.src / f"{i}.npz") as f:
            Z, rel = effective_rows(f[k], "Tyler2")
        buf, loss = encode(W, Z, rel, fn, j.conditional)
        raw = (j.src / f"{i}.R.3.{k}.bin").read_bytes()
        assert digest(raw) == layers[str(i)][k]["hash"]["R"]
        converted = convert(raw)
        assert len(converted) == len(buf)
        np.testing.assert_array_equal(unpack(converted), j.unpack(raw))
        item = dict(
            sha=digest(buf),
            rot=digest(converted),
            orig=digest(raw),
            loss=loss,
            size=len(buf),
        )
        atomic(path, buf)
        atomic(log, json.dumps(item, allow_nan=False).encode())
    return i


def score(split):
    path = g.cache / (split + ".json")
    if not path.exists():
        row = g.flow(test[split], "D", 3)
        if split == "wiki":
            row["wiki"] = row.pop("alice")
            assert not row.pop("frank")
        atomic(path, json.dumps(row, allow_nan=False).encode())
    return json.loads(path.read_text())


def run(root, cache, model, lib, stage):
    global layers, fn, test
    fn = kernel(lib)
    ref = json.loads((j.FOLDER / f"{model}.json").read_text())
    layers = json.loads((j.FOLDER / f"{model}_layers.json").read_text())
    j.src = cache / ref["fingerprint"]
    j.model_file = root / model / "model.safetensors"
    with j.model_file.open("rb") as f:
        j.start = 8 + int.from_bytes(f.read(8), "little")
        j.meta = json.loads(f.read(j.start - 8))
    srcs = j.SOURCES + [
        Path(__file__),
        Path(j.__file__),
        Path("qcalib/compact.py"),
        Path("qcalib/coset.cpp"),
        j.BASE / "compact-coset" / "FREEZE.md",
    ]
    hashes = {str(p): digest(p.read_bytes()) for p in srcs}
    g.cache = cache / (
        "d-"
        + digest(
            json.dumps(
                [hashes, ref["fingerprint"], digest(lib.read_bytes())], sort_keys=True
            ).encode()
        )
    )
    g.cache.mkdir(exist_ok=True)
    g.depth = len(layers)
    if stage == "encode":
        with j.model_file.open("rb") as f:
            sha = hashlib.file_digest(f, "sha256").hexdigest()
        assert (
            sha + "  " + model + "/model.safetensors"
            in (j.OUT / "g32.sha256").read_text().splitlines()
        )
        with mp.get_context("fork").Pool(5 if model == "smol" else 4) as pool:
            for i in pool.imap_unordered(work, range(g.depth)):
                print(model, i, flush=True)
        return
    assert stage == "score"
    shared = json.loads((j.FOLDER / f"{model}_shared.json").read_text())
    g.params, tokens, g.cfg = g.data(root, model)
    assert ref["tokens"] == {k: digest(v.tobytes()) for k, v in tokens.items()}
    g.unpack = unpack
    wiki = "\n\n".join(pq.read_table(root / "wt2_test.parquet")["text"].to_pylist())
    ids = (
        Tokenizer.from_file(str(root / model / "tokenizer.json"))
        .encode(wiki, add_special_tokens=False)
        .ids
    )
    test = {
        "wiki": np.asarray(ids[131072:133120], dtype=np.int64).reshape(8, 256),
        "books": np.vstack((tokens["alice"], tokens["frank"])),
    }
    assert digest(test["wiki"].tobytes()) == shared["wiki"]
    with mp.get_context("fork").Pool(2) as pool:
        rows = pool.map(score, ["books", "wiki"])
    entries = [
        json.loads(g.path(i, "D", 3, k).with_suffix(".json").read_text())
        for i in range(g.depth)
        for k in j.GROUPS
    ]
    assert rows[0]["sha256"] == rows[1]["sha256"] and rows[0]["bytes"] == sum(
        r["size"] for r in entries
    )
    out = dict(
        rows=rows,
        entries=entries,
        model=model,
        src=ref["fingerprint"],
        sources=hashes,
        argv=sys.argv,
        encode_argv=sys.argv[:-1] + ["encode"],
        fingerprint=g.cache.name,
        compiler=ref["env"]["compiler"],
        library=digest(lib.read_bytes()),
        wiki=shared["wiki"],
    )
    atomic(
        j.FOLDER / f"{model}_compact.json",
        (json.dumps(out, indent=1, allow_nan=False) + "\n").encode(),
    )


if __name__ == "__main__":
    run(
        Path(sys.argv[1]),
        Path(sys.argv[2]),
        sys.argv[3],
        Path(sys.argv[4]),
        sys.argv[5],
    )
