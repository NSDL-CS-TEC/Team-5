#!/usr/bin/env bash
# All experiments of the assignment. Each line is one run; finished runs are skipped (results/<name>/metrics.json).
set -u
cd "$(dirname "$0")"
run () { name=$1; shift; [ -f results/$name/metrics.json ] && return; python3 simclr.py --config configs/base.yaml --set run_name=$name "$@" > logs/$name.log 2>&1; }
mkdir -p logs results

run base                                                   # tau=0.2, B=256 (shared point of the sweeps)
for t in 0.05 0.1 0.5 1.0; do run tau$t tau=$t; done       # temperature sweep at B=256
for b in 32 64 128 512; do run bs$b batch_size=$b; done    # batch-size sweep at tau=0.2, fixed 25 epochs
run steps_bs32 batch_size=32 epochs=3                      # batch-size sweep at ~950 optimizer steps
run steps_bs64 batch_size=64 epochs=6
run steps_bs128 batch_size=128 epochs=12
run steps_bs512 batch_size=512 epochs=50
for p in 0.125 0.25 0.5; do run dup$p dup_frac=$p; done    # planted false negatives (near-duplicates)
run dup0.5_masked dup_frac=0.5 mask_false_negatives=true   # oracle: same batches, duplicates removed from the denominator
run tau0.05_dup0.5 tau=0.05 dup_frac=0.5                   # false negatives at low temperature
run tau0.05_dup0.5_masked tau=0.05 dup_frac=0.5 mask_false_negatives=true
for s in 1 2; do run base_seed$s seed=$s; done             # seed noise of the base point
run random_init train=false                                # untrained encoder (lower reference)
