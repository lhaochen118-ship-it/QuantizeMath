"""Large-scale end-to-end check on GPU (Kaggle T4 x2): perplexity after sequential layer-wise
quantization of every decoder linear of a dense LLM (Qwen2/Llama-style) or an MoE LLM
(OLMoE-style, all experts), comparing

  rtn       : round-to-nearest
  default   : GPTQ with the standard 1% damping
  fixed     : GPTQ with a fixed relative damping run["rel"] for every matrix (baseline for cv)
  cv        : GPTQ with damping chosen per matrix by K-fold CV over calibration *sequences*
              (held-out Lemma-1 risk, weight-independent; [ChenYeh]-style unit CV)
  stein_cv  : cv damping + Stein-GPTQ shrinkage of each step's compensation (Prop. 5)

Quantizer: asymmetric min-max (GPTQ default), per output channel or group-wise; fixed column
order (no act-order). Calibration: C4 train (GPTQ protocol); evaluation: WikiText-2 test and
C4 validation (256 x seqlen), as in GPTQ.

The damping chosen by CV depends only on the calibration activations, not on the weights or
the bit width, so it is computed in the first cv job for a given calibration budget and reused
by later jobs with the same budget (logged as rel_source="cache").

Precision: by default the model is stored and run in fp16. A run with prec="fp32" keeps the
model on the host in 16 bits but casts each decoder layer (and embeddings, final norm, lm_head)
to fp32 on the GPU for every forward pass; quantized layers are then stored on the host in bf16
(fp32 range, so large quantized weights cannot overflow to inf). A full fp32 copy of a 7B model
(~30 GB) does not fit on 2x T4 or in the Kaggle host RAM, hence this layer-wise scheme.
A run with diag=true writes diag_<tag>.json: per matrix max|W|, max|Q| and the number of
quantized entries that are non-finite or exceed the fp16 range; per layer the max |activation|
over finite entries and the number of non-finite activation rows after the layer.
job["rel_init"] = {"seed_ncal": {matrix: rel}} preloads CV damping from an earlier kernel.

Configuration: the JOB dict below (filled in by make_kernels.py), or --job JSON on the CLI.
"""
import gc
import gzip
import json
import math
import os
import random
import sys
import time

import torch
import torch.nn.functional as F

JOB = None  # replaced by make_kernels.py

torch.set_grad_enabled(False)
T0 = time.time()
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "qcal_out"
os.makedirs(OUT, exist_ok=True)
NG = torch.cuda.device_count()
DEV0 = "cuda:0" if NG else "cpu"
DEV1 = "cuda:1" if NG > 1 else DEV0
RELS = [1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]


def mv(t, dev, dtype=None):
    """Move a tensor; GPU<->GPU copies are routed through host memory because direct peer
    copies raised illegal-memory-access errors on Kaggle T4 x2 machines."""
    dev = torch.device(dev)
    if t.device != dev and t.device.type == "cuda" and dev.type == "cuda":
        t = t.cpu()
    return t.to(dev, dtype) if dtype is not None else t.to(dev)
DT = None   # compute dtype on GPU: None = keep fp16 storage dtype, torch.float32 for prec="fp32"
QSTORE = torch.float16  # host storage dtype of quantized layers
FP16_MAX = 65504.0
K = 4      # CV folds (by calibration sequence)
BS = 4     # sequences per forward batch


def log(*a):
    msg = " ".join(str(x) for x in (f"[{(time.time() - T0) / 60:6.1f}m]",) + a)
    print(msg, flush=True)  # visible through `kaggle kernels logs` while running
    with open(os.path.join(OUT, "progress.log"), "a") as f:
        print(msg, file=f, flush=True)


# ----------------------------------------------------------------------------- data
def hf_file(repo, fn, kind="dataset"):
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo, fn, repo_type=kind, local_dir="/tmp/qdata")


def c4_docs(fn):
    with gzip.open(hf_file("allenai/c4", fn), "rt") as f:
        return [json.loads(line)["text"] for line in f]


def calib_c4(tok, nseq, seqlen, seed=0):
    docs = c4_docs("en/c4-train.00000-of-01024.json.gz")
    rnd = random.Random(seed)
    out = []
    while len(out) < nseq:
        ids = tok(docs[rnd.randint(0, len(docs) - 1)], return_tensors="pt").input_ids[0]
        if len(ids) <= seqlen:
            continue
        s = rnd.randint(0, len(ids) - seqlen - 1)
        out.append(ids[s:s + seqlen])
    return torch.stack(out)


def eval_sets(tok, seqlen):
    import pyarrow.parquet as pq
    wt = pq.read_table(hf_file("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet")).column("text").to_pylist()
    ids = tok("\n\n".join(wt), return_tensors="pt").input_ids[0]
    n = len(ids) // seqlen
    wt2 = ids[: n * seqlen].view(n, seqlen)
    val = c4_docs("en/c4-validation.00000-of-00008.json.gz")
    ids = tok(" ".join(val[:1100]), return_tensors="pt").input_ids[0]
    c4 = ids[: 256 * seqlen].view(256, seqlen)
    return {"wikitext2": wt2[: len(wt2) // BS * BS], "c4": c4}


# ----------------------------------------------------------------------------- model plumbing
def load_model(path):
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float16, low_cpu_mem_usage=True,
                                             attn_implementation="sdpa")
    m.config.use_cache = False
    m.eval()
    m.model.embed_tokens.to(DEV0) if DT is None else m.model.embed_tokens.to(DEV0, DT)
    if getattr(m.model, "rotary_emb", None) is not None:
        m.model.rotary_emb.to(DEV0)
    m.model.norm.to(DEV0) if DT is None else m.model.norm.to(DEV0, DT)
    m.lm_head.to(DEV0) if DT is None else m.lm_head.to(DEV0, DT)
    return m


class _Catch(torch.nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.inner = inner
        self.store = None

    def forward(self, hs, *args, **kw):
        self.store = (hs, kw)
        raise _Stop


class _Stop(Exception):
    pass


def embed(model, ids):
    """Hidden states entering layer 0 (N, s, h) on DEV0, plus layer kwargs for batch size BS."""
    layers = model.model.layers
    cat = _Catch(layers[0])
    layers[0] = cat
    hs, kw = [], None
    try:
        for i in range(0, len(ids), BS):
            try:
                model.model(input_ids=ids[i:i + BS].to(DEV0), use_cache=False)
            except _Stop:
                pass
            hs.append(cat.store[0])
            if kw is None and cat.store[0].shape[0] == BS:
                kw = {k: v for k, v in cat.store[1].items() if k not in ("past_key_value", "past_key_values")}
                kw["use_cache"] = False
    finally:
        layers[0] = cat.inner
    return torch.cat(hs), kw


def layer_fwd(layer, hs, kw):
    for i in range(0, hs.shape[0], BS):
        out = layer(hs[i:i + BS], **kw)
        hs[i:i + BS] = out[0] if isinstance(out, tuple) else out
    return hs


def is_moe(layer):
    return hasattr(layer, "mlp") and hasattr(layer.mlp, "experts")


class Experts:
    """Uniform (E, out, in) access to expert weights for ModuleList or fused-tensor layouts."""

    def __init__(self, mlp, cfg):
        self.ex = mlp.experts
        self.H = cfg.hidden_size
        self.I = getattr(cfg, "moe_intermediate_size", None) or cfg.intermediate_size
        self.list = isinstance(self.ex, torch.nn.ModuleList)
        self.E = len(self.ex) if self.list else getattr(cfg, "num_experts", None) or cfg.num_local_experts

    def gate_up(self):  # (E, 2I, H)
        if self.list:
            return torch.stack([torch.cat([e.gate_proj.weight, e.up_proj.weight]) for e in self.ex])
        w = self.ex.gate_up_proj
        return w if w.shape[1] == 2 * self.I else w.transpose(1, 2)

    def down(self):  # (E, H, I)
        if self.list:
            return torch.stack([e.down_proj.weight for e in self.ex])
        w = self.ex.down_proj
        return w if w.shape[1] == self.H else w.transpose(1, 2)

    def set_gate_up(self, W):
        W = W.to(QSTORE if DT is None else DT)
        if self.list:
            for e, m in enumerate(self.ex):
                m.gate_proj.weight.data.copy_(W[e, : self.I])
                m.up_proj.weight.data.copy_(W[e, self.I:])
        else:
            w = self.ex.gate_up_proj
            w.data.copy_(W if w.shape[1] == 2 * self.I else W.transpose(1, 2))

    def set_down(self, W):
        W = W.to(QSTORE if DT is None else DT)
        if self.list:
            for e, m in enumerate(self.ex):
                m.down_proj.weight.data.copy_(W[e])
        else:
            w = self.ex.down_proj
            w.data.copy_(W if w.shape[1] == self.H else W.transpose(1, 2))


def dense_groups(layer):
    a = layer.self_attn
    g = [("attn_in", [a.q_proj, a.k_proj, a.v_proj]), ("o_in", [a.o_proj])]
    if not is_moe(layer):
        m = layer.mlp
        g += [("mlp_in", [m.gate_proj, m.up_proj]), ("down_in", [m.down_proj])]
    return g


# ----------------------------------------------------------------------------- statistics
BIG_D = 8192  # fold statistics of wider inputs are kept in host RAM


class Acc:
    """Per-fold second moments sum_x x x^T (fp32) and token counts. Dense keys with d > BIG_D
    keep only the current fold on DEV1 and flush finished folds to host memory (batches are
    ordered by fold), so that K full d x d matrices never sit on one 15 GB GPU."""

    def __init__(self):
        self.H, self.n, self.cur, self.bad = {}, {}, {}, 0

    def add(self, key, X, fold, B=None, b=0):
        X = mv(X.reshape(-1, X.shape[-1]), DEV1, torch.float32)
        fin = torch.isfinite(X).all(1)
        if not bool(fin.all()):  # fp16 overflow in a few tokens: drop them from the statistics
            self.bad += int((~fin).sum())
            X = X[fin]
        d = X.shape[1]
        if B is None and d > BIG_D:
            if key not in self.H:
                self.H[key] = torch.zeros(K, d, d)
                self.n[key] = torch.zeros(K)
            c = self.cur.get(key)
            if c is not None and c[0] != fold:
                self.flush(key)
                c = None
            if c is None:
                c = self.cur[key] = [fold, torch.zeros(d, d, device=DEV1)]
            c[1].addmm_(X.T, X)
            self.n[key][fold] += X.shape[0]
            return
        if key not in self.H:
            shape = (K, d, d) if B is None else (B, K, d, d)
            self.H[key] = torch.zeros(shape, device=DEV1)
            self.n[key] = torch.zeros(shape[:-2], device=DEV1)
        if B is None:
            self.H[key][fold].addmm_(X.T, X)
            self.n[key][fold] += X.shape[0]
        else:
            self.H[key][b, fold].addmm_(X.T, X)
            self.n[key][b, fold] += X.shape[0]

    def flush(self, key=None):
        for k in ([key] if key else list(self.cur)):
            c = self.cur.pop(k, None)
            if c is not None:
                self.H[k][c[0]] += c[1].cpu()
        torch.cuda.empty_cache()


def collect(layer, hs, kw, cfg):
    acc, hooks, state = Acc(), [], {"fold": 0}

    def lin_hook(key):
        def f(m, inp, out):
            acc.add(key, inp[0], state["fold"])
        return f

    a = layer.self_attn
    hooks.append(a.q_proj.register_forward_hook(lin_hook("attn_in")))
    hooks.append(a.o_proj.register_forward_hook(lin_hook("o_in")))
    if is_moe(layer):
        mlp = layer.mlp
        ex = Experts(mlp, cfg)
        Wgu, kk = ex.gate_up(), cfg.num_experts_per_tok
        act = torch.nn.functional.silu

        def moe_hook(m, inp, out):
            X = inp[0].reshape(-1, inp[0].shape[-1])
            r = mlp.gate(X)
            if isinstance(r, tuple):  # router returning (weights/scores, indices, ...)
                ints = [t for t in r if torch.is_tensor(t) and not t.is_floating_point()]
                top = ints[0] if ints else r[0].topk(kk, dim=-1).indices
            else:
                top = r.topk(kk, dim=-1).indices
            for e in range(ex.E):
                Xe = X[(top == e).any(1)]
                if Xe.shape[0] == 0:
                    continue
                acc.add("e_in", Xe, state["fold"], ex.E, e)
                g, u = (Xe @ Wgu[e].T).split(ex.I, dim=-1)
                acc.add("e_down", act(g) * u, state["fold"], ex.E, e)
        hooks.append(mlp.register_forward_hook(moe_hook))
    else:
        m = layer.mlp
        hooks.append(m.gate_proj.register_forward_hook(lin_hook("mlp_in")))
        hooks.append(m.down_proj.register_forward_hook(lin_hook("down_in")))
    nb = hs.shape[0] // BS
    for bi in range(nb):  # sequences are ordered so that each batch lies in one fold
        state["fold"] = (bi * K) // nb
        layer(hs[bi * BS:(bi + 1) * BS], **kw)
    for h in hooks:
        h.remove()
    acc.flush()
    return acc


# ----------------------------------------------------------------------------- linear algebra
def damped(H, rel):
    d = H.shape[-1]
    md = H.diagonal(dim1=-2, dim2=-1).mean(-1)
    md = torch.where(md > 0, md, torch.ones_like(md))
    A = H.clone()
    A.diagonal(dim1=-2, dim2=-1).add_((rel * md)[..., None] if torch.is_tensor(rel) else rel * md[..., None])
    return A


def _chol(A, upper=False):
    L, info = torch.linalg.cholesky_ex(A, upper=upper)
    jit = 1e-6
    while (info > 0).any():
        md = A.diagonal(dim1=-2, dim2=-1).mean(-1)
        bad = (info > 0).to(A.dtype)
        A = A.clone()
        A.diagonal(dim1=-2, dim2=-1).add_((bad * jit * md)[..., None])
        L, info = torch.linalg.cholesky_ex(A, upper=upper)
        jit *= 10
        if jit > 1:
            raise RuntimeError("cholesky failed")
    return L


def upper_chol_inv(A):
    """Upper U with A^{-1} = U^T U (memory-lean: at most two d x d temporaries alive).
    Batched cholesky_inverse over many large matrices raised illegal-memory-access errors on
    Kaggle T4 (torch cu130), so batches are processed one matrix at a time."""
    if A.dim() > 2 and A.shape[0] > 1:
        return torch.stack([upper_chol_inv(A[i:i + 1])[0] for i in range(A.shape[0])])
    L = _chol(A)
    Ainv = torch.cholesky_inverse(L)
    del L
    return _chol(Ainv, upper=True)


def feedback(U):
    return U / U.diagonal(dim1=-2, dim2=-1)[..., :, None]


def lemma1_risk(U, Hv):
    """sum_t c_t^T Hv c_t with c_t the GPTQ feedback rows; U is consumed."""
    U.div_(U.diagonal(dim1=-2, dim2=-1).clone()[..., :, None])
    M = U @ Hv
    return M.mul_(U).sum((-1, -2))


def cv_rel(Hf, nf, chunk=16):
    """Hf (B, K, d, d) fold sums, nf (B, K) fold counts -> chosen relative damping (B,)."""
    B = Hf.shape[0]
    out = torch.ones(B, device=DEV1)
    for c0 in range(0, B, chunk):
        Hc, nc = Hf[c0:c0 + chunk], nf[c0:c0 + chunk].to(DEV1)
        N = nc.sum(1)
        curve = torch.zeros(Hc.shape[0], len(RELS), device=DEV1)
        cnt = torch.zeros(Hc.shape[0], device=DEV1)
        Hs = Hc.sum(1)
        for k in range(K):
            ntr, nv = N - nc[:, k], nc[:, k]
            ok = (nv > 0) & (ntr > 0)
            Htr = (Hs - Hc[:, k]).to(DEV1).div_(ntr.clamp_min(1)[:, None, None])
            Hv = Hc[:, k].to(DEV1)
            for i, r in enumerate(RELS):
                risk = lemma1_risk(upper_chol_inv(damped(Htr, r)), Hv) / nv.clamp_min(1)
                curve[:, i] += torch.where(ok, risk, torch.zeros_like(risk))
            cnt += ok.float()
            del Htr, Hv
        del Hs
        best = torch.tensor(RELS, device=DEV1)[curve.argmin(1)] * (K - 1) / K
        out[c0:c0 + chunk] = torch.where((cnt == K) & (N >= 24), best, torch.ones_like(best))
    return out


def stein_factors(U, H, n):
    """Baranchik-type step shrinkage (Proposition 5). U from the damped A, H in-sample second
    moment (normalized), n tokens (B,). Steps with n - p_t + 3 <= 0 are left unshrunk."""
    d = H.shape[-1]
    C = feedback(U)
    Dh = ((C @ H) * C).sum(-1)
    Hd = H.diagonal(dim1=-2, dim2=-1).clamp_min(1e-20)
    R2 = (1 - Dh / Hd).clamp(1e-12, 1.0)
    p = torch.arange(d - 1, -1, -1, device=H.device, dtype=H.dtype)
    den = n[:, None] - p + 3
    c = ((p - 2) / den.clamp_min(1e-9)).clamp_min(0)
    s = (1 - c * (1 - R2) / R2).clamp_min(0)
    return torch.where((p >= 3) & (den > 0), s, torch.ones_like(s))


# ----------------------------------------------------------------------------- quantization
def qparams(x, maxq):
    xmin = x.amin(-1, keepdim=True).clamp(max=0)
    xmax = x.amax(-1, keepdim=True).clamp(min=0)
    z = (xmin == 0) & (xmax == 0)
    xmin, xmax = torch.where(z, -torch.ones_like(xmin), xmin), torch.where(z, torch.ones_like(xmax), xmax)
    scale = (xmax - xmin) / maxq
    return scale, torch.round(-xmin / scale)


def qdq(x, scale, zero, maxq):
    return scale * (torch.clamp(torch.round(x / scale) + zero, 0, maxq) - zero)


def rtn(W, bits, group):
    maxq = 2 ** bits - 1
    W = W.float()
    if not group:
        return qdq(W, *qparams(W, maxq), maxq)
    sh = W.shape
    Wg = W.reshape(*sh[:-1], sh[-1] // group, group)
    return qdq(Wg, *qparams(Wg, maxq), maxq).reshape(sh)


def gptq(W, U, bits, group, s=None):
    """Batched GPTQ: W (B, m, d), U (B, d, d) upper with A^{-1} = U^T U; s (B, d) step shrinkage."""
    maxq = 2 ** bits - 1
    W = W.float().clone()
    B, m, d = W.shape
    if s is not None:
        dg = U.diagonal(dim1=-2, dim2=-1).clone()
        U = U * s[:, :, None]
        U.diagonal(dim1=-2, dim2=-1).copy_(dg)
    block = group or 128
    if not group:
        scale, zero = qparams(W, maxq)
    Q = torch.empty_like(W)
    for i1 in range(0, d, block):
        i2 = min(i1 + block, d)
        W1 = W[:, :, i1:i2].clone()
        Err = torch.zeros_like(W1)
        U1 = U[:, i1:i2, i1:i2]
        if group:
            scale, zero = qparams(W1, maxq)
        for j in range(i2 - i1):
            w = W1[:, :, j:j + 1]
            q = qdq(w, scale, zero, maxq)
            Q[:, :, i1 + j:i1 + j + 1] = q
            e = (w - q) / U1[:, j, j][:, None, None]
            W1[:, :, j:] -= e * U1[:, j:j + 1, j:]
            Err[:, :, j:j + 1] = e
        if i2 < d:
            W[:, :, i2:] -= Err @ U[:, i1:i2, i2:]
    return Q


def solve(Wb, Hf, nf, job, cache_key, rel_cache, recs, name):
    """Quantize a batch of matrices Wb (B, m, d) that share per-item statistics Hf (B,K,d,d)."""
    meth, bits, group = job["method"], job["bits"], job.get("group")
    N = nf.sum(1).to(DEV1)
    H = (Hf.sum(1) / N.to(Hf.device).clamp_min(1)[:, None, None]).to(DEV1)
    if meth == "default":
        rel, src = torch.full_like(N, 1e-2), "fixed"
    elif meth == "fixed":
        rel, src = torch.full_like(N, float(job["rel"])), "fixed"
    elif cache_key in rel_cache:
        rel, src = rel_cache[cache_key].to(N.device), "cache"
    else:
        rel, src = cv_rel(Hf, nf), "cv"
        rel_cache[cache_key] = rel.cpu()
    U = upper_chol_inv(damped(H, rel))
    s = stein_factors(U, H, N) if meth == "stein_cv" else None
    Q = gptq(mv(Wb, DEV1), U, bits, group, s)
    empty = N == 0  # never-routed expert: no data, fall back to RTN
    if empty.any():
        Q[empty] = rtn(mv(Wb[empty], DEV1), bits, group)
    d = Wb.shape[-1]
    for b in range(Wb.shape[0]):
        recs.append(dict(m=name, b=b, n=int(N[b]), d=d, rel=float(rel[b]), src=src,
                         s=float(s[b].mean()) if s is not None else None))
    return Q


def gpu(layer):
    """Move a decoder layer to DEV0 in the compute dtype; returns its host dtype."""
    d0 = next(layer.parameters()).dtype
    layer.to(DEV0) if DT is None else layer.to(DEV0, DT)
    return d0


def act_stats(hs):
    """(max |x| over finite entries, number of rows with a non-finite entry), batch by batch."""
    amax, bad = 0.0, 0
    for i in range(0, hs.shape[0], BS):
        x = hs[i:i + BS].float()
        fin = torch.isfinite(x)
        bad += int((~fin.all(-1)).sum())
        if fin.any():
            amax = max(amax, float(x[fin].abs().max()))
    return amax, bad


def quantize_layer(li, layer, acc, cfg, job, rel_cache, recs, diag=None):
    for key, lins in dense_groups(layer):
        W = mv(torch.cat([l.weight for l in lins]), DEV1)[None]
        if job["method"] == "rtn":
            Q = rtn(W, job["bits"], job.get("group"))
        else:
            Q = solve(W, acc.H[key][None], acc.n[key][None], job, f"{li}:{key}", rel_cache, recs, f"{li}:{key}")
        if diag is not None:
            diag.append(dict(m=f"{li}:{key}", wmax=float(W.abs().max()), qmax=float(Q.nan_to_num(0, 0, 0).abs().max()),
                             q_nonfinite=int((~torch.isfinite(Q)).sum()), q_over_fp16=int((Q.abs() > FP16_MAX).sum())))
        r0 = 0
        for l in lins:
            r1 = r0 + l.weight.shape[0]
            l.weight.data.copy_(mv(Q[0, r0:r1], l.weight.device, l.weight.dtype))
            r0 = r1
        del W, Q
        if acc is not None:
            acc.H.pop(key, None)
        torch.cuda.empty_cache()
    if is_moe(layer):
        ex = Experts(layer.mlp, cfg)
        for key, get, put in [("e_in", ex.gate_up, ex.set_gate_up), ("e_down", ex.down, ex.set_down)]:
            W = mv(get(), DEV1)
            if job["method"] == "rtn":
                Q = rtn(W, job["bits"], job.get("group"))
            else:
                Q = torch.empty_like(W, dtype=torch.float32)
                for c0 in range(0, ex.E, 16):  # chunk experts to bound memory
                    sl = slice(c0, c0 + 16)
                    Q[sl] = solve(W[sl], acc.H[key][sl], acc.n[key][sl], job, f"{li}:{key}:{c0}", rel_cache,
                                  recs, f"{li}:{key}:{c0}")
            put(mv(Q, DEV0))
            del W, Q
            if acc is not None:
                acc.H.pop(key, None)
    torch.cuda.empty_cache()


def run_quant(model, cal, job, rel_cache, diag=None):
    cfg, recs = model.config, []
    layers = model.model.layers
    if job["method"] == "rtn":
        for li, layer in enumerate(layers):
            gpu(layer)
            quantize_layer(li, layer, None, cfg, job, rel_cache, recs, diag)
            layer.to("cpu", QSTORE)
        return recs
    # order sequences so that consecutive blocks of len/K form the K folds
    hs, kw = embed(model, cal)
    if diag is not None:
        a, b = act_stats(hs)
        diag.append(dict(m="embed:out", amax=a, nonfinite_rows=b))
    for li, layer in enumerate(layers):
        gpu(layer)
        acc = collect(layer, hs, kw, cfg)
        if acc.bad:
            log(f"layer {li}: dropped {acc.bad} non-finite activation rows from statistics")
        quantize_layer(li, layer, acc, cfg, job, rel_cache, recs, diag)
        del acc
        torch.cuda.empty_cache()
        hs = layer_fwd(layer, hs, kw)
        if diag is not None:
            a, b = act_stats(hs)
            diag.append(dict(m=f"{li}:out", amax=a, nonfinite_rows=b))
            q = [r for r in diag if r["m"].startswith(f"{li}:") and "qmax" in r]
            log(f"diag layer {li}: act max {a:.4g}, non-finite rows {b}, max|Q| {max(r['qmax'] for r in q):.4g}, "
                f"Q>fp16 {sum(r['q_over_fp16'] for r in q)}")
        layer.to("cpu", QSTORE)
    del hs
    torch.cuda.empty_cache()
    return recs


def ppl(model, ids, chunk=64):
    nll, cnt = 0.0, 0
    for c0 in range(0, len(ids), chunk):
        x = ids[c0:c0 + chunk]
        hs, kw = embed(model, x)
        for layer in model.model.layers:
            d0 = gpu(layer)
            hs = layer_fwd(layer, hs, kw)
            layer.to("cpu", d0)
        for i in range(hs.shape[0]):
            logits = model.lm_head(model.model.norm(hs[i:i + 1]))[0].float()
            nll += F.cross_entropy(logits[:-1], x[i, 1:].to(DEV0), reduction="sum").item()
            cnt += x.shape[1] - 1
        del hs
        torch.cuda.empty_cache()
    return math.exp(nll / cnt)


# ----------------------------------------------------------------------------- driver
def main():
    job = JOB if JOB is not None else json.loads(sys.argv[sys.argv.index("--job") + 1])
    global DEV1
    if job.get("single_gpu"):
        DEV1 = DEV0
    import transformers
    log("env", torch.__version__, transformers.__version__, [torch.cuda.get_device_name(i) for i in range(NG)])
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    path = snapshot_download(job["model"], local_dir=f"/tmp/models/{job['model'].replace('/', '__')}",
                             allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "tokenizer*"])
    tok = AutoTokenizer.from_pretrained(path)
    seqlen = job.get("seqlen", 2048)
    evs = eval_sets(tok, seqlen)
    ncal_max = max([r.get("ncal", 0) for r in job["runs"]] + [K * BS])
    cal_sets = {}  # calibration seed -> sequences; each seed gives its own nested subsets
    for sd in sorted({r.get("seed", 0) for r in job["runs"]}):
        cal_sets[sd] = calib_c4(tok, ncal_max, seqlen, seed=sd)
    log("data ready", {k: tuple(v.shape) for k, v in evs.items()}, "cal seeds", sorted(cal_sets))
    rel_caches = {}
    for k, v in job.get("rel_init", {}).items():  # damping chosen by CV in an earlier kernel
        sd, n = (int(x) for x in k.split("_"))
        rel_caches[(sd, n)] = {m: torch.tensor([r]) for m, r in v.items()}
        log("preloaded CV damping", k, len(v), "matrices")
    global DT, QSTORE
    budget = job.get("budget_h", 11.0) * 3600
    for run in job["runs"]:
        est = run.get("est_min", 30) * 60
        if time.time() - T0 + est > budget:
            log("SKIP (time budget)", run)
            continue
        t = time.time()
        fp32 = run.get("prec") == "fp32"
        DT, QSTORE = (torch.float32, torch.bfloat16) if fp32 else (None, torch.float16)
        model = load_model(path)
        recs, diag = [], ([] if run.get("diag") else None)
        if run["method"] != "fp":
            cal = cal_sets[run.get("seed", 0)][: run["ncal"]] if run["method"] != "rtn" else None
            rc = rel_caches.setdefault((run.get("seed", 0), run.get("ncal")), {})
            try:
                recs = run_quant(model, cal, run, rc, diag)
            except torch.cuda.OutOfMemoryError as e:  # noqa: PERF203
                log("OOM", run, repr(e)[:200])
                del model
                gc.collect()
                torch.cuda.empty_cache()
                continue
        tq = time.time() - t
        res = {k: ppl(model, v) for k, v in evs.items()}
        rels = [r["rel"] for r in recs]
        row = dict(model=job["model"], **run, seqlen=seqlen, **{f"ppl_{k}": v for k, v in res.items()},
                   quant_min=tq / 60, total_min=(time.time() - t) / 60,
                   n_mats=len(recs), mean_log10_rel=(sum(math.log10(r) for r in rels) / len(rels)) if rels else None,
                   frac_n_lt_d=(sum(r["n"] < r["d"] for r in recs) / len(recs)) if recs else None,
                   peak_gb=[round(torch.cuda.max_memory_allocated(i) / 2 ** 30, 2) for i in range(NG)])
        with open(os.path.join(OUT, "results.jsonl"), "a") as f:
            f.write(json.dumps(row) + "\n")
        tag = f"{run['method']}{run.get('rel', '')}_b{run.get('bits')}_g{run.get('group')}_n{run.get('ncal')}"
        if run.get("seed", 0):
            tag += f"_s{run['seed']}"
        if fp32:
            tag += "_fp32"
        with open(os.path.join(OUT, f"damping_{tag}.json"), "w") as f:
            json.dump(recs, f)
        if diag is not None:
            with open(os.path.join(OUT, f"diag_{tag}.json"), "w") as f:
                json.dump(diag, f)
        log("DONE", tag, {k: round(v, 3) for k, v in res.items()}, f"{row['total_min']:.1f} min")
        del model
        gc.collect()
        torch.cuda.empty_cache()
    log("ALL DONE")


if __name__ == "__main__":
    main()
