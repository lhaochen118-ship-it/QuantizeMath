# Environment probe pushed once to Kaggle before the real jobs (it sat in the GPU queue >10 min and was deleted,
# so it never produced output). Prints GPU/torch/transformers versions, OLMoE/Qwen layer layouts and C4 download speed.
import os, sys, time, json, subprocess, shutil, inspect
print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)
import torch, transformers
print("torch", torch.__version__, "transformers", transformers.__version__, "cuda", torch.cuda.is_available(), torch.cuda.device_count())
print(subprocess.run(["free", "-g"], capture_output=True, text=True).stdout)
for p in ["/kaggle/working", "/tmp", "/root"]:
    print(p, shutil.disk_usage(p))
from transformers import AutoConfig, AutoModelForCausalLM
for name in ["allenai/OLMoE-1B-7B-0924", "Qwen/Qwen2.5-7B"]:
    t = time.time()
    cfg = AutoConfig.from_pretrained(name)
    print(name, "config ok", round(time.time() - t, 1), "s")
    print(cfg)
    with torch.device("meta"):
        m = AutoModelForCausalLM.from_config(cfg)
    lay = m.model.layers[0]
    print(lay)
    print("layer forward sig:", inspect.signature(lay.forward))
    print([(n, tuple(p.shape)) for n, p in lay.named_parameters()][:12])
    if hasattr(lay, "mlp") and hasattr(lay.mlp, "experts"):
        import transformers.models.olmoe.modeling_olmoe as mo
        print(inspect.getsource(type(lay.mlp).forward))
        print(inspect.getsource(type(lay.mlp.experts).forward) if hasattr(type(lay.mlp.experts), "forward") else "")
# download speed
from huggingface_hub import hf_hub_download
t = time.time()
p = hf_hub_download("allenai/c4", "en/c4-validation.00000-of-00008.json.gz", repo_type="dataset", local_dir="/tmp/data")
print("c4 val shard", os.path.getsize(p) / 1e6, "MB in", round(time.time() - t, 1), "s")
