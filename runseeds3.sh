#!/bin/bash
# leftovers: v7 measures for the original digits CNN and fmnist1000 random forest, seeds 1-4
cd "$(dirname "$0")"
for S in 1 2 3 4; do
  python3 -m gm.run --mode v7 --families cnn --datasets digits --replay results --seed $S --out results_seeds/v7_s$S
  python3 -m gm.run --mode v7 --families rf --datasets fmnist1000 --replay results --seed $S --out results_seeds/v7_s$S
done
echo LEFTOVER DONE
