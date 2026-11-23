#!/bin/bash
# 5-seed robustness (seeds 1-4 added to seed 0) for the stochastic families (rf, gbm, mlp) in the core collections
# and the v8 / v7 runs. Resumable. Run as: ./runseeds.sh 0 2 & ./runseeds.sh 1 2 &
cd "$(dirname "$0")"
i=$1; k=$2; F=rf,gbm,mlp; X=fmnist3000,fmnist1000
for S in 1 2 3 4; do
  python3 -m gm.run --mode full --families $F --exclude $X --replay results --seed $S --shard $i/$k --out results_seeds/orig_s$S
  python3 -m gm.run --collection pmlb --mode full --families $F --replay results_pmlb --seed $S --shard $i/$k --out results_seeds/pmlb_s$S
  python3 -m gm.run --collection external --mode full --families $F --replay results_external --seed $S --shard $i/$k --out results_seeds/ext_s$S
done
for S in 1 2 3 4; do
  python3 -m gm.run --collection pmlb --mode v8 --families $F --replay results_pmlb --seed $S --shard $i/$k --out results_seeds/v8_s$S
  python3 -m gm.run --collection external --mode v8 --families $F --replay results_external --seed $S --shard $i/$k --out results_seeds/v8_s$S
  python3 -m gm.run --mode v8 --families $F --exclude $X --replay results --seed $S --shard $i/$k --out results_seeds/v8_s$S
done
for S in 1 2 3 4; do
  python3 -m gm.run --collection pmlb --mode v7 --families $F --replay results_pmlb --seed $S --shard $i/$k --out results_seeds/v7_s$S
  python3 -m gm.run --collection external --mode v7 --families $F --replay results_external --seed $S --shard $i/$k --out results_seeds/v7_s$S
  python3 -m gm.run --mode v7 --families $F --exclude $X --replay results --seed $S --shard $i/$k --out results_seeds/v7_s$S
done
echo "QUEUE $i DONE"
