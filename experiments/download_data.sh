#!/bin/bash
# Download the data and models used by the CPU experiments (exact commands used in the original session).
# usage: bash experiments/download_data.sh WORKDIR   -> WORKDIR/data (WikiText-2 parquet), WORKDIR/hf (HF cache)
set -e
W=${1:?usage: download_data.sh WORKDIR}
mkdir -p "$W/data" "$W/hf"
for s in train test; do
  curl -sL -o "$W/data/wt2_$s.parquet" \
    "https://huggingface.co/api/datasets/Salesforce/wikitext/parquet/wikitext-2-raw-v1/$s/0.parquet"
done
python3 - "$W/hf" <<'PY'
import sys
from huggingface_hub import snapshot_download
# Qwen2.5-0.5B was downloaded for a dense-model layer-wise check that was never run (see docs/HANDOFF.md).
for m in ["ibm-granite/granite-3.0-1b-a400m-base", "Qwen/Qwen2.5-0.5B"]:
    print(snapshot_download(m, cache_dir=sys.argv[1]))
PY
# The GPU pipeline (experiments/kaggle/qcal_e2e_gpu.py) downloads its own data on Kaggle:
#   C4 calibration: allenai/c4 en/c4-train.00000-of-01024.json.gz ; C4 validation: en/c4-validation.00000-of-00008.json.gz
#   WikiText-2 test from Salesforce/wikitext (wikitext-2-raw-v1).
