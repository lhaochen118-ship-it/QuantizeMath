#!/bin/bash
cd $REPO
export HF_HUB_OFFLINE=1
while pgrep -f layerwise_validation.py > /dev/null; do sleep 20; done
python3 experiments/damping_scaling.py --act $SCRATCH/act --out experiments/results > $SCRATCH/scaling.log 2>&1
python3 experiments/stein_real.py --act $SCRATCH/act --cache $SCRATCH/hf --out experiments/results 2>&1 | grep -v Loading > $SCRATCH/stein.log
for cfg in "rtn 3 8" "default 3 8" "cv 3 8" "default 3 64" "cv 3 64" "rtn 4 8" "default 4 8" "cv 4 8"; do
  set -- $cfg
  python3 experiments/e2e_moe_ppl.py --data $SCRATCH/data --cache $SCRATCH/hf --method $1 --bits $2 --ncal $3 2>&1 | grep -v Loading > $SCRATCH/e2e_cur.log
  tail -1 $SCRATCH/e2e_cur.log >> $SCRATCH/e2e.log
done
echo QUEUE_DONE >> $SCRATCH/e2e.log
