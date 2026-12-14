#!/bin/bash
cd $REPO
export HF_HUB_OFFLINE=1
while pgrep -f layerwise_validation.py > /dev/null; do sleep 30; done
for cfg in "rtn 3 8" "default 3 8" "cv 3 8" "rtn 4 8" "default 4 8" "cv 4 8" "default 3 64" "cv 3 64"; do
  set -- $cfg
  python3 experiments/e2e_moe_ppl.py --data $SCRATCH/data --cache $SCRATCH/hf --method $1 --bits $2 --ncal $3 2>&1 | grep -v Loading | tail -2
done
