#!/bin/bash
# usage: progress.sh START_EPOCH TOTAL_EST_MIN ACC1/KERNEL1 [ACC2/KERNEL2 ...]
# Prints one compact line: an estimated % bar (elapsed / estimated total, capped at 99% while running)
# and the state of each kernel. Kaggle exposes no logs while a kernel runs, so % is time-based.
t0=$1; tot=$2; shift 2
el=$(( ($(date +%s)-t0)/60 )); pct=$(( el*100/tot )); [ $pct -gt 99 ] && pct=99
line=""; done_all=1
for ak in "$@"; do
  acc=${ak%%/*}; f=/root/.kaggle_$acc/access_token; [ -f $f ] || f=/root/.kaggle/access_token
  s=$(KAGGLE_API_TOKEN=$(cat $f) kaggle kernels status $ak 2>&1 | grep -o 'KernelWorkerStatus\.[A-Z_]*' | sed 's/KernelWorkerStatus\.//')
  case "$s" in RUNNING|QUEUED) done_all=0;; esac
  line="$line ${ak#*/}:$s"
done
[ $done_all = 1 ] && pct=100
bar=$(printf '%*s' $((pct/5)) '' | tr ' ' '#'); printf '[%-20s] %3d%% |%s\n' "$bar" "$pct" "$line"
