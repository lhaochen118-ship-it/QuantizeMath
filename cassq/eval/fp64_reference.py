"""fp64 reference capture: run the model in fp64 and keep, per layer, the
exact scan inputs (x, B, C, dt, A, D) in per-head layout.

lean=True replaces the framework's chunked scan during the capture forward by
this project's fp64 ``ssd_forward`` (parity with the framework ~1e-16
relative, test M14). The framework's reference path materialises a
(chunks, l, l, heads, N) tensor (~13 GB at 2048 tokens for Mamba2-130m), so
lean mode is required for longer sequences / larger models on a 15 GB host.
Default: lean when T * heads exceeds the 130m/2048 setting (the setting of
the first Wave 2 runs, which used the framework path).

Measured 16/12/2026 (512 tokens, 130m): captured inputs differ between the two
modes by 1.2e-6 relative, because the framework scan hard-casts to fp32
(`.float()`) even in an fp64 model. Lean mode is therefore the *more* exact
fp64 reference. Certificates are unaffected either way: they concern the scan
evaluated on whatever inputs were captured, with the fp64 reference recurrence
on those same inputs."""
import torch

from ..model import mamba2_adapter as ma


def capture_layers(model, ids, lean=None, keep=None):
    """keep: optional set of layer indices to store (memory: at 32K tokens one 130m layer is ~0.5 GB of fp64
    inputs; storing all 24 layers OOM-killed the 30 GB Kaggle session, audit D9). keep implies lean."""
    T = ids.shape[-1]
    if keep is not None:
        lean = True
    if lean is None:
        lean = T * model.config.num_heads > 2048 * 24
    st = {}
    # backbone only: the LM head is not needed for capture, and at 32K tokens fp64 logits alone are
    # T x vocab x 8 B ~ 13 GB (this OOM-killed the 32K runs; audit D9)
    fwd = getattr(model, "backbone", model)
    with ma.capture_scans(st), torch.no_grad():
        if lean:
            from .quality import make_scan_fn
            import transformers.models.mamba2.modeling_mamba2 as mm
            inner = make_scan_fn(model.config.chunk_size)
            orig = mm.mamba2_scan_forward          # the capture wrapper installed above

            def lean_fn(module, hidden_states, B, C, dt, cache, **kw):
                if keep is not None and module.layer_idx not in keep:
                    return inner(module, hidden_states, B, C, dt)
                st[module.layer_idx] = dict(x=hidden_states.detach().clone(), B=B.detach().clone(),
                                            C=C.detach().clone(), dt_raw=dt.detach().clone(), module=module)
                return inner(module, hidden_states, B, C, dt)
            mm.mamba2_scan_forward = lean_fn
            try:
                fwd(ids)
            finally:
                mm.mamba2_scan_forward = orig
        else:
            fwd(ids)
    out = {}
    for li, c in st.items():
        out[li] = ma.ssm_inputs(c["module"], c["x"], c["B"], c["C"], c["dt_raw"])
    return out
