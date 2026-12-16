"""Build Kaggle kernels for the CASS-Q NEXT_RUNS batch.

  python research/cassq/kaggle/make_cassq_kernels.py OUTDIR KAGGLE_USER JOB [JOB ...]
  KAGGLE_API_TOKEN=... kaggle kernels push -p OUTDIR/<job>   (add --accelerator NvidiaTeslaT4 for gpu jobs)

Each kernel embeds a tarball (cassq/, scripts/, WikiText-2 test parquet),
pins transformers==5.27.1 (the version the code was written against), runs a
list of commands one after another and leaves every output under
/kaggle/working/out (plus progress.log). No credentials are stored here.
"""
import base64, io, json, os, sys, tarfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
DATA = os.environ.get("CASSQ_DATA", "/tmp/claude-0/s/557519446265/scratchpad/data")
R = "python scripts/run_model_eval.py"
OUT = "/kaggle/working/out"
MAINQ = "int8_rn,int6_rn,int4_rn,int8_sr,int4_sr,bf16,fp16"

JOBS = {
    # B1/E3: 32K chunk-level certificates and 8K decode (default + realized/outputs setups)
    "cassq-long": dict(gpu=False, cmds=[
        f"{R} cert {OUT} --seqlen 32768 --windows 1 --chunks 256 --topologies sequential --quants int8_rn,int8_rn_g32,int8_sr,bf16 --tag _32k",
        f"{R} cert {OUT} --seqlen 32768 --windows 1 --chunks 256 --topologies sequential --quants int8_rn,int8_rn_g32,bf16 --scope outputs --defect realized --tag _32k_outreal",
        f"{R} decode {OUT} --seqlen 8192 --windows 1 --chunk 256 --quants int8_rn,int8_sr,bf16 --defect realized --tag _8k_real",
        f"{R} decode {OUT} --seqlen 8192 --windows 1 --chunk 256 --quants int8_rn,bf16 --tag _8k"]),
    # B3: 780m / 1.3b replication
    "cassq-big": dict(gpu=False, cmds=[
        f"{R} cert {OUT} --size 780m --seqlen 2048 --windows 2 --chunks 256 --topologies sequential --quants int8_rn,int8_rn_g32,int8_sr,bf16 --tag _main",
        f"{R} cert {OUT} --size 780m --seqlen 2048 --windows 2 --chunks 256 --topologies sequential --quants int8_rn,int8_rn_g32,bf16 --scope outputs --defect realized --tag _outreal",
        f"{R} cert {OUT} --size 1.3b --seqlen 2048 --windows 2 --chunks 256 --topologies sequential --quants int8_rn,int8_rn_g32,int8_sr,bf16 --tag _main",
        f"{R} cert {OUT} --size 1.3b --seqlen 2048 --windows 2 --chunks 256 --topologies sequential --quants int8_rn,int8_rn_g32,bf16 --scope outputs --defect realized --tag _outreal"]),
    # re-tests of the setups that failed before (criteria 3/4, A2) under alternative setups
    "cassq-setups": dict(gpu=False, cmds=[
        f"{R} cert {OUT} --seqlen 2048 --windows 4 --chunks 256 --topologies sequential --quants {MAINQ},int8_rn_g32,int8_rn_col,int6_rn_g32 --scope outputs --defect realized --tag _main_outreal",
        f"{R} cert {OUT} --seqlen 2048 --windows 4 --chunks 256 --topologies sequential --quants int8_rn,int8_rn_g32,int8_rn_col,bf16 --defect realized --tag _main_allreal",
        f"{R} cert {OUT} --seqlen 2048 --windows 4 --chunks 256 --topologies sequential --quants int8_rn,int8_rn_g32,bf16 --scope outputs --tag _main_outbound",
        f"{R} cert {OUT} --seqlen 2048 --windows 2 --chunks 64 --quants int8_rn,int8_sr,bf16 --scope outputs --defect realized --tag _topo_outreal",
        f"{R} cert {OUT} --seqlen 2048 --windows 2 --chunks 64 --quants int8_rn,bf16 --scope outputs --tag _topo_outbound",
        f"{R} cert {OUT} --seqlen 2048 --windows 2 --chunks 64 --quants int8_rn,bf16 --defect realized --tag _topo_allreal",
        f"{R} decode {OUT} --seqlen 2048 --windows 2 --chunk 256 --quants bf16,fp16,int8_rn,int8_rn_col --defect realized --tag _real"]),
    # B5 / E2: perplexity for 370m and extra 130m formats (ppl-aware targets)
    "cassq-ppl": dict(gpu=False, cmds=[
        f"{R} ppl {OUT} --size 370m --seqlen 2048 --windows 8 --ppl_cfgs exact_fp64,int8_rn,int8_rn_g32,int6_rn,int4_rn,bf16",
        f"{R} ppl {OUT} --seqlen 2048 --windows 16 --ppl_cfgs int8_rn_g32,int8_rn_col,int5_rn,int6_rn_g32,int4_rn_g32,int4_rn_col --tag _extra"]),
    # R2a: rank-1 two-sided scales, ppl on 370m and 780m (D7)
    "cassq-r1ppl": dict(gpu=False, cmds=[
        f"{R} ppl {OUT} --size 370m --seqlen 2048 --windows 8 --ppl_cfgs int4_rn_g32,int4_rn_r1,int4_rn_r1_g32,int8_rn_r1,int6_rn_r1 --tag _r1",
        f"{R} ppl {OUT} --size 780m --seqlen 2048 --windows 4 --ppl_cfgs exact_fp64,int4_rn,int4_rn_g32,int4_rn_r1_g32,int8_rn_r1 --tag _r1"]),
    # A3: PyTorch-level GPU micro-benchmark of state-cache formats vs exact replay
    "cassq-gpubench": dict(gpu=True, cmds=["python scripts/gpu_cache_bench.py " + OUT + "/gpu_cache_bench.jsonl"]),
}

RUNNER = r'''
import base64, io, os, subprocess, sys, tarfile, time
OUT = "/kaggle/working/out"; os.makedirs(OUT, exist_ok=True)
LOG = open("/kaggle/working/progress.log", "a")
def log(m):
    LOG.write(time.strftime("%H:%M:%S ") + m + "\n"); LOG.flush(); print(m, flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.27.1"], check=False)
W = "/kaggle/working/cq"; os.makedirs(W, exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode(TAR))).extractall(W)
env = dict(os.environ, CASSQ_DATA=W + "/data", CASSQ_THREADS=str(os.cpu_count() or 4), PYTHONUNBUFFERED="1")
for i, c in enumerate(CMDS):
    log(f"[{i+1}/{len(CMDS)}] start: {c}")
    t0 = time.time()
    with open(f"{OUT}/cmd{i+1}.stdout", "w") as fo:
        r = subprocess.run(c, shell=True, cwd=W, env=env, stdout=fo, stderr=subprocess.STDOUT)
    log(f"[{i+1}/{len(CMDS)}] exit {r.returncode} after {time.time()-t0:.0f}s")
log("ALL DONE")
'''


def tarball():
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for sub in ("cassq", "scripts"):
            tf.add(os.path.join(ROOT, sub), arcname=sub,
                   filter=lambda ti: None if "__pycache__" in ti.name else ti)
        tf.add(os.path.join(DATA, "wt2_test.parquet"), arcname="data/wt2_test.parquet")
    return base64.b64encode(buf.getvalue()).decode()


def main(outdir, user, jobs):
    tar = tarball()
    for name in jobs:
        job = JOBS[name]
        d = os.path.join(outdir, name); os.makedirs(d, exist_ok=True)
        fn = name.replace("-", "_") + ".py"
        code = f"TAR = {tar!r}\nCMDS = {json.dumps(job['cmds'])}\n" + RUNNER
        open(os.path.join(d, fn), "w").write(code)
        meta = dict(id=f"{user}/{name}", title=name, code_file=fn, language="python", kernel_type="script",
                    is_private=True, enable_gpu=job["gpu"], enable_tpu=False, enable_internet=True,
                    dataset_sources=[], kernel_sources=[], competition_sources=[], model_sources=[])
        json.dump(meta, open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)
        print(name, len(job["cmds"]), "commands")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
