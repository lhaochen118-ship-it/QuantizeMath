# CPU run queues (as actually used in the original session)

Set `REPO` to the checkout and `SCRATCH` to a work directory holding `data/` (WikiText-2 parquet files),
`hf/` (Hugging Face cache) and `act/` (activations from `collect_activations.py`), then run the scripts.
`queue3.sh` is the order the final CPU results were produced in; `queue.sh` and `queue2.sh` are earlier
versions kept for traceability. The sequence-fold runs were started by hand afterwards:

    python3 experiments/e2e_moe_ppl.py --data $SCRATCH/data --cache $SCRATCH/hf --method cv_seq --bits 3 --ncal 64
    python3 experiments/e2e_moe_ppl.py --data $SCRATCH/data --cache $SCRATCH/hf --method cv_seq --bits 3 --ncal 8

Each Granite end-to-end run takes 2-55 minutes on CPU; run it with a long timeout. Logs are in
`experiments/results/logs/`.
