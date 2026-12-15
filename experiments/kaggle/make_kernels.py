"""Write Kaggle kernel folders (script + kernel-metadata.json) for the GPU runs.

    python experiments/kaggle/make_kernels.py OUTDIR KAGGLE_USER
    kaggle kernels push -p OUTDIR/qcal-olmoe --accelerator NvidiaTeslaT4

No credentials are stored here; the Kaggle CLI reads them from ~/.kaggle.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def runs(ncals, bits_list, est):
    r = [dict(method="fp", est_min=est[0])]
    r += [dict(method="rtn", bits=b, group=g, est_min=est[0]) for b, g in bits_list]
    for n in ncals:
        for b, g in bits_list:
            for m in ["cv", "default", "stein_cv"]:
                r.append(dict(method=m, bits=b, group=g, ncal=n, est_min=est[1] if n == ncals[0] else est[2]))
    return r


JOBS = {
    "qcal-olmoe": dict(model="allenai/OLMoE-1B-7B-0924", seqlen=2048, budget_h=11.3, single_gpu=True,
                       runs=runs([16, 128], [(3, 128), (4, None)], (10, 25, 40))),
    # fp, rtn(3, g128) and default(3, g128, 16 seqs) finished in the first run (results/kaggle/qwen7b_run1.jsonl)
    "qcal-qwen7b": dict(model="Qwen/Qwen2.5-7B", seqlen=2048, budget_h=11.3, runs=[
        dict(method="cv", bits=3, group=128, ncal=16, est_min=50),
        dict(method="stein_cv", bits=3, group=128, ncal=16, est_min=40),
        dict(method="cv", bits=3, group=128, ncal=128, est_min=90),
        dict(method="default", bits=3, group=128, ncal=128, est_min=60),
        dict(method="stein_cv", bits=3, group=128, ncal=128, est_min=60),
        dict(method="rtn", bits=4, group=None, est_min=25),
        dict(method="cv", bits=4, group=None, ncal=16, est_min=40),
        dict(method="default", bits=4, group=None, ncal=16, est_min=40),
        dict(method="stein_cv", bits=4, group=None, ncal=16, est_min=40)]),
    # extra calibration seeds for OLMoE (seed 0 is in results/kaggle/olmoe_results.jsonl)
    "qcal-olmoe-seeds": dict(model="allenai/OLMoE-1B-7B-0924", seqlen=2048, budget_h=11.3, single_gpu=True, runs=[
        dict(method=m, bits=b, group=g, ncal=n, seed=sd, est_min=40)
        for sd in (1, 2) for n in (16, 128) for b, g in [(3, 128), (4, None)] for m in ("cv", "default", "stein_cv")]),
    # follow-ups to qcal-qwen7b (results/kaggle/qwen7b_results.jsonl):
    # (1) GPTQ-1% at 128 sequences diverged (NaN) in fp16: rerun with fp32 compute + diagnostics,
    #     the same run in fp16 with diagnostics (where does the overflow start?), and the fp32 FP baseline.
    "qcal-qwen7b-fp32": dict(model="Qwen/Qwen2.5-7B", seqlen=2048, budget_h=11.3, runs=[
        dict(method="default", bits=3, group=128, ncal=128, prec="fp32", diag=True, est_min=90),
        dict(method="default", bits=3, group=128, ncal=128, diag=True, est_min=60),
        dict(method="fp", prec="fp32", est_min=40),
        dict(method="default", bits=3, group=128, ncal=16, prec="fp32", diag=True, est_min=60)]),
    # (2) the two 4-bit runs skipped for lack of time; stein_cv reuses the CV damping of the first kernel.
    "qcal-qwen7b-4bit": dict(model="Qwen/Qwen2.5-7B", seqlen=2048, budget_h=11.3, runs=[
        dict(method="default", bits=4, group=None, ncal=16, diag=True, est_min=40),
        dict(method="stein_cv", bits=4, group=None, ncal=16, est_min=45)],
        rel_init_from={"0_16": "qwen7b_damping/damping_cv_b4_gNone_n16.json"}),
    # baseline: fixed large damping for every matrix (does a constant match CV? see docs/HANDOFF.md 5.5).
    # The CV grid tops out at rel 0.75, so 3.0 probes beyond it.
    "qcal-olmoe-fixed": dict(model="allenai/OLMoE-1B-7B-0924", seqlen=2048, budget_h=11.3, single_gpu=True, runs=[
        dict(method="fixed", rel=r, bits=b, group=g, ncal=n, est_min=12)
        for n in (16, 128) for b, g in [(3, 128), (4, None)] for r in (0.1, 0.3, 1.0, 3.0)]),
    "qcal-olmoe-fixed-seeds": dict(model="allenai/OLMoE-1B-7B-0924", seqlen=2048, budget_h=11.3, single_gpu=True,
                                   runs=[dict(method="fixed", rel=r, bits=b, group=g, ncal=16, seed=sd, est_min=12)
                                         for sd in (1, 2) for b, g in [(3, 128), (4, None)] for r in (0.1, 0.3, 1.0, 3.0)]),
    "qcal-qwen7b-fixed": dict(model="Qwen/Qwen2.5-7B", seqlen=2048, budget_h=11.3, runs=[
        dict(method="fixed", rel=r, bits=b, group=g, ncal=n, diag=(n == 128), est_min=45 if n == 16 else 70)
        for b, g, n in [(3, 128, 16), (4, None, 16), (3, 128, 128)] for r in (0.1, 0.3, 1.0)]),
}


def resolve(job):
    """Turn rel_init_from (paths under experiments/results/kaggle) into an inline rel_init dict."""
    job = dict(job)
    src = job.pop("rel_init_from", None)
    if src:
        base = os.path.join(HERE, "..", "results", "kaggle")
        job["rel_init"] = {k: {r["m"]: r["rel"] for r in json.load(open(os.path.join(base, f)))}
                           for k, f in src.items()}
    return job


def main(out, user, only=None):
    src = open(os.path.join(HERE, "qcal_e2e_gpu.py")).read()
    for name, job in JOBS.items():
        if only and name not in only:
            continue
        job = resolve(job)
        d = os.path.join(out, name)
        os.makedirs(d, exist_ok=True)
        code = src.replace("JOB = None  # replaced by make_kernels.py", "JOB = json.loads(" + repr(json.dumps(job)) + ")")
        assert code != src
        fn = name.replace("-", "_") + ".py"
        open(os.path.join(d, fn), "w").write(code)
        meta = dict(id=f"{user}/{name}", title=name, code_file=fn, language="python", kernel_type="script",
                    is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=True,
                    dataset_sources=[], kernel_sources=[], competition_sources=[], model_sources=[])
        json.dump(meta, open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)
        print(d, len(job["runs"]), "runs")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
