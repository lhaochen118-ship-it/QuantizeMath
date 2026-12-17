"""Build Kaggle kernels for the CASS-Q NEXT_RUNS batch.

  python research/cassq/kaggle/make_cassq_kernels.py OUTDIR KAGGLE_USER JOB [JOB ...]
  KAGGLE_API_TOKEN=... kaggle kernels push -p OUTDIR/<job>   (add --accelerator NvidiaTeslaT4 for gpu jobs)

Each kernel embeds a tarball (cassq/, scripts/, WikiText-2 test parquet),
pins transformers==5.27.1 (the version the code was written against), runs a
list of commands one after another and leaves every output under
/kaggle/working/out (plus progress.log). No credentials are stored here.

Wave 5: a job may set par=k: its commands then run k at a time (process pool),
each with CASSQ_THREADS = cpu_count // k. On the 4-core Kaggle CPU sessions the
per-command torch work is small-tensor and scales poorly with threads, so k
processes give more throughput than k-fold threads (RAM permitting: 30 GB).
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

    # ------------------------------------------------------------------ Wave 5 (NEXT_RUNS R2b-f, R3a-c, B1, B6)
    # R2f + R2c + R2d: MAIN 130m, state-only + realized (the P5 setting) and all-node bound (MAIN default)
    "cassq-w5-r2main": dict(gpu=False, par=3, cmds=[
        f"{R} cert {OUT} --seqlen 2048 --windows 4 --chunks 256 --topologies sequential --quants int8_rn_r1,int8_rn_r1_g32,int6_rn_r1_g32 --scope outputs --defect realized --tag _r2f_a",
        f"{R} cert {OUT} --seqlen 2048 --windows 4 --chunks 256 --topologies sequential --quants int4_rn_r1_g32,int4_rn_r1p2_g32,int4_rn_r1lag_g32 --scope outputs --defect realized --tag _r2f_b",
        f"{R} cert {OUT} --seqlen 2048 --windows 4 --chunks 256 --topologies sequential --quants int8_sr_r1_g32,int4_sr_r1_g32,int8_rn_r1_g32,int4_rn_r1_g32 --tag _r2c_all"]),
    # R2b + R2c: decode 8K with rank-1 states (realized defects; SR with T7 v3b). One kernel per quantizer:
    # an 8K all-layer capture is too large to run three at once in 30 GB.
    "cassq-w5-r2dec-a": dict(gpu=False, cmds=[
        f"{R} decode {OUT} --seqlen 8192 --windows 1 --chunk 256 --quants int4_rn_r1_g32 --defect realized --tag _8k_r1_a"]),
    "cassq-w5-r2dec-b": dict(gpu=False, cmds=[
        f"{R} decode {OUT} --seqlen 8192 --windows 1 --chunk 256 --quants int8_rn_r1_g32 --defect realized --tag _8k_r1_b"]),
    "cassq-w5-r2dec-c": dict(gpu=False, cmds=[
        f"{R} decode {OUT} --seqlen 8192 --windows 1 --chunk 256 --quants int4_sr_r1_g32 --defect realized --tag _8k_r1_c"]),
    # R2a on 1.3b (370m / 780m done)
    "cassq-w5-r1ppl13": dict(gpu=False, par=2, cmds=[
        f"{R} ppl {OUT} --size 1.3b --seqlen 2048 --windows 4 --ppl_cfgs exact_fp64,int4_rn_r1_g32,int8_rn_r1 --tag _r1_a",
        f"{R} ppl {OUT} --size 1.3b --seqlen 2048 --windows 4 --ppl_cfgs int4_rn,int4_rn_g32 --tag _r1_b"]),
    # R2c/R2d ppl (130m, same 16 windows as the earlier 130m ppl) + state-only ppl (scope outputs)
    "cassq-w5-ppl130": dict(gpu=False, par=3, cmds=[
        f"{R} ppl {OUT} --seqlen 2048 --windows 16 --ppl_cfgs int4_sr_r1_g32,int4_rn_r1p2_g32 --tag _w5_a",
        f"{R} ppl {OUT} --seqlen 2048 --windows 16 --ppl_cfgs int4_rn_r1lag_g32,int4_sr_g32 --tag _w5_b",
        f"{R} ppl {OUT} --seqlen 2048 --windows 16 --scope outputs --ppl_cfgs int4_rn,int4_rn_r1_g32,int8_rn --tag _w5_stateonly"]),
    # R3a/R3c: periodic quantized (recurrence-driving) checkpoints every 16 tokens; NOT ReplaySSM's scheme (PRIOR_ART_AUDIT §9) (chunk 16, state-only, realized; SR checkpoints with T7 v3b)
    "cassq-w5-r3": dict(gpu=False, par=3, cmds=[
        f"{R} cert {OUT} --seqlen 2048 --windows 2 --chunks 16 --topologies sequential --quants int8_rn,int8_rn_g32,int4_rn_r1_g32,bf16,fp8_e4m3,fp8_e5m2 --scope outputs --defect realized --tag _r3a",
        f"{R} cert {OUT} --seqlen 2048 --windows 2 --chunks 16 --topologies sequential --quants int8_sr,int4_sr_r1_g32 --scope outputs --defect realized --tag _r3c",
        f"{R} ppl {OUT} --seqlen 2048 --windows 16 --chunk 16 --scope outputs --ppl_cfgs exact_fp64,int8_rn,int4_rn_r1_g32,bf16,fp8_e4m3,fp8_e5m2 --tag _r3a"]),
    # B6: MAIN (T7 v3b) and P5 setting on windows 4..7 (windows 0..3 already in wave2 / kaggle/setups)
    "cassq-w5-b6": dict(gpu=False, par=2, cmds=[
        f"{R} cert {OUT} --seqlen 2048 --windows 4 --win_start 4 --chunks 256 --topologies sequential --tag _main_v3_w4to7",
        f"{R} cert {OUT} --seqlen 2048 --windows 4 --win_start 4 --chunks 256 --topologies sequential --quants int8_rn,int8_rn_g32,int8_rn_col,bf16 --scope outputs --defect realized --tag _main_outreal_w4to7"]),
    # A3 follow-ups R2e/R3b on GPU (only the new configurations)
    "cassq-w5-gpubench": dict(gpu=True, cmds=["python scripts/gpu_cache_bench.py " + OUT + "/gpu_cache_bench_w5.jsonl --wave5"]),
}
# Wave 5b: R3a variations (one cfg per command; exact baseline = kaggle/w5/r3 ppl exact_fp64, same windows)
_P16 = f"{R} ppl {OUT} --seqlen 2048 --windows 16 --scope outputs"
JOBS["cassq-w5b-r3v1"] = dict(gpu=False, par=4, cmds=[
    f"{_P16} --chunk 16 --ppl_cfgs {c} --tag _r3v_c16_{c}" for c in ("int8_rn_g32", "int8_rn_r1_g32", "fp8s_e4m3_g32", "int6_rn_r1_g32")])
JOBS["cassq-w5b-r3v2"] = dict(gpu=False, par=4, cmds=[
    f"{_P16} --chunk 64 --ppl_cfgs int4_rn_r1_g32 --tag _r3v_c64_int4_rn_r1_g32",
    f"{_P16} --chunk 64 --ppl_cfgs int8_rn --tag _r3v_c64_int8_rn",
    f"{_P16} --chunk 16 --ppl_cfgs fp8s_e5m2_g32 --tag _r3v_c16_fp8s_e5m2_g32",
    f"{R} cert {OUT} --seqlen 2048 --windows 2 --chunks 16 --topologies sequential --quants fp8s_e4m3_g32,fp8s_e5m2_g32,int8_rn_r1_g32,int6_rn_r1_g32 --scope outputs --defect realized --tag _r3v"])
# B1: 32K on the 20 layers not yet run (0, 6, 12, 18 done), same two settings as kaggle/long; 2 kernels x par 2
_L32 = [l for l in range(24) if l not in (0, 6, 12, 18)]
_G32 = [_L32[4 * i:4 * i + 4] for i in range(5)]
for _k, _gs in enumerate((_G32[:3], _G32[3:])):
    _cmds = []
    for _g in _gs:
        _grp, _t = ",".join(map(str, _g)), "-".join(map(str, _g))
        _cmds += [f"{R} cert {OUT} --seqlen 32768 --windows 1 --chunks 256 --topologies sequential --layers {_grp} --quants int8_rn,int8_rn_g32,int8_sr,bf16 --tag _32k_L{_t}",
                  f"{R} cert {OUT} --seqlen 32768 --windows 1 --chunks 256 --topologies sequential --layers {_grp} --quants int8_rn,int8_rn_g32,bf16 --scope outputs --defect realized --tag _32k_L{_t}_outreal"]
    JOBS[f"cassq-w5-32k{_k}"] = dict(gpu=False, par=2, cmds=_cmds)

RUNNER = r'''
import base64, io, os, subprocess, sys, tarfile, time
OUT = "/kaggle/working/out"; os.makedirs(OUT, exist_ok=True)
LOG = open("/kaggle/working/progress.log", "a")
def log(m):
    LOG.write(time.strftime("%H:%M:%S ") + m + "\n"); LOG.flush(); print(m, flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.27.1"], check=False)
W = "/kaggle/working/cq"; os.makedirs(W, exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode(TAR))).extractall(W)
env = dict(os.environ, CASSQ_DATA=W + "/data", CASSQ_THREADS=str(max(1, (os.cpu_count() or 4) // PAR)), PYTHONUNBUFFERED="1")
running, todo = {}, list(enumerate(CMDS))
while todo or running:
    while todo and len(running) < PAR:
        i, c = todo.pop(0)
        log(f"[{i+1}/{len(CMDS)}] start: {c}")
        fo = open(f"{OUT}/cmd{i+1}.stdout", "w")
        running[i] = (subprocess.Popen(c, shell=True, cwd=W, env=env, stdout=fo, stderr=subprocess.STDOUT), fo, time.time())
    time.sleep(5)
    for i in list(running):
        pr, fo, t0 = running[i]
        if pr.poll() is not None:
            fo.close(); del running[i]
            log(f"[{i+1}/{len(CMDS)}] exit {pr.returncode} after {time.time()-t0:.0f}s")
import shutil; shutil.rmtree(W, ignore_errors=True)   # keep only out/ + progress.log in the kernel output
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
        code = f"TAR = {tar!r}\nCMDS = {json.dumps(job['cmds'])}\nPAR = {job.get('par', 1)}\n" + RUNNER
        open(os.path.join(d, fn), "w").write(code)
        meta = dict(id=f"{user}/{name}", title=name, code_file=fn, language="python", kernel_type="script",
                    is_private=True, enable_gpu=job["gpu"], enable_tpu=False, enable_internet=True,
                    dataset_sources=[], kernel_sources=[], competition_sources=[], model_sources=[])
        json.dump(meta, open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)
        print(name, len(job["cmds"]), "commands")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
