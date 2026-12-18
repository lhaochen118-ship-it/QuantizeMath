"""CPU batch-one projection timing on frozen V9 buffers."""

import ctypes
import json
import os
import platform
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from schur_audit import OUT, digest, read

from qcalib.compact import BASIS, convert, unpack


def bench(cache, lib):
    cpu = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cpu})
    fn = ctypes.CDLL(str(lib.resolve()))
    F = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    I = ctypes.c_int
    fn.dense.argtypes = [I, I, F, F, F]
    fn.packed.argtypes = [I, I, ctypes.c_char_p, F, F, F, I]
    fn.dense.restype = fn.packed.restype = None
    rng = np.random.default_rng(12007)
    bank = BASIS.astype("f")
    rows = []
    for model in ["smol", "qwen"]:
        for i in [1, 10, 20]:
            t = read(model)
            with np.load(cache / t["fingerprint"] / f"{i}.npz") as f:
                x = f["mlp"][0].astype("f")
            for mode in ["R", "J"]:
                if mode == "J":
                    src = read(model + "_shared")
                    sha = src["layers"][4 * i + 2]["sha"]
                else:
                    src = t
                    sha = read(model + "_layers")[str(i)]["mlp"]["hash"]["R"]
                raw = (
                    cache / src["fingerprint"] / f"{i}.{mode}.3.mlp.bin"
                ).read_bytes()
                assert digest(raw) == sha
                buf = convert(raw)
                A = unpack(buf)
                w = np.ascontiguousarray(A, dtype="f")
                m, d = w.shape
                truth = A @ x.astype(float)
                out = np.empty(m, dtype="f")
                jobs = {
                    "dense": lambda: fn.dense(m, d, w, x, out),
                    "scalar": lambda: fn.packed(m, d, buf, bank, x, out, 0),
                    "avx": lambda: fn.packed(m, d, buf, bank, x, out, 1),
                }
                errors = {}
                ns = {k: [] for k in jobs}
                for key, job in jobs.items():
                    for _ in range(3):
                        job()
                    errors[key] = float(
                        np.linalg.norm(truth - out) / np.linalg.norm(truth)
                    )
                    assert errors[key] < 1e-5
                for _ in range(31):
                    for key in rng.permutation(list(jobs)):
                        job = jobs[key]
                        start = perf_counter_ns()
                        job()
                        ns[str(key)].append(perf_counter_ns() - start)
                rows.append(
                    dict(
                        model=model,
                        i=i,
                        mode=mode,
                        m=m,
                        d=d,
                        size=len(buf),
                        sha=digest(buf),
                        raw=sha,
                        errors=errors,
                        ns=ns,
                    )
                )
    return dict(
        cpu=cpu,
        model_name=next(
            line.split(":")[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        ),
        platform=platform.machine(),
        argv=sys.argv,
        seed=12007,
        compiler="g++ 14.2 -shared -fPIC -march=native -O3 -ffast-math",
        sources={
            str(p): digest(p.read_bytes())
            for p in (
                Path(__file__),
                Path("qcalib/packed_gemv.cpp"),
                Path("ideas/01-minimax-rotation/packed-gemv/FREEZE.md"),
            )
        },
        rows=rows,
    )


if __name__ == "__main__":
    (OUT / "gemv.json").write_text(
        json.dumps(bench(Path(sys.argv[1]), Path(sys.argv[2])), indent=1) + "\n"
    )
