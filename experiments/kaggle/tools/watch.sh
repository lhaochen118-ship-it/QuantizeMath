#!/bin/bash
# usage: watch.sh ACCOUNT KERNEL RUN_MINUTES
# Waits up to 10 min in QUEUED (then prints STILL_QUEUED and exits); once RUNNING, waits RUN_MINUTES
# (or until it stops) and prints progress lines from the live log.
acc=$1; k=$2; rm=$3
f=/root/.kaggle_$acc/access_token; [ -f $f ] || f=/root/.kaggle/access_token; export KAGGLE_API_TOKEN=$(cat $f)
st() { kaggle kernels status $acc/$k 2>&1 | grep -o 'KernelWorkerStatus\.[A-Z_]*'; }
t0=$(date +%s)
while s=$(st); [ "$s" = "KernelWorkerStatus.QUEUED" ]; do
  [ $(( $(date +%s)-t0 )) -ge 600 ] && { echo "$acc/$k STILL_QUEUED_10MIN"; exit 0; }
  sleep 20
done
t1=$(date +%s)
while [ "$s" = "KernelWorkerStatus.RUNNING" ] && [ $(( $(date +%s)-t1 )) -lt $(( rm*60 )) ]; do sleep 30; s=$(st); done
echo "$acc/$k $s"
kaggle kernels logs $acc/$k 2>&1 | python3 -c "
import sys,json
raw=sys.stdin.read()
try: txt=''.join(x['data'] for x in json.loads(raw))
except Exception: txt=raw
print('\n'.join([l for l in txt.splitlines() if l.startswith('[') or 'Error' in l][-12:]))"
