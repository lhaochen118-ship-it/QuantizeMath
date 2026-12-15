#!/bin/bash
# usage: wait_done.sh MAX_MIN ACC1/KERNEL1 [ACC2/KERNEL2 ...]; exits when any kernel stops running or MAX_MIN passes
max=$1; shift; t0=$(date +%s)
while [ $(( $(date +%s)-t0 )) -lt $(( max*60 )) ]; do
  for ak in "$@"; do
    acc=${ak%%/*}
    f=/root/.kaggle_$acc/access_token; [ -f $f ] || f=/root/.kaggle/access_token
    s=$(KAGGLE_API_TOKEN=$(cat $f) kaggle kernels status $ak 2>&1 | grep -o 'KernelWorkerStatus\.[A-Z_]*')
    case "$s" in *RUNNING|*QUEUED) ;; *) echo "$ak $s"; exit 0;; esac
  done
  sleep 60
done
echo "still running after $max min"
