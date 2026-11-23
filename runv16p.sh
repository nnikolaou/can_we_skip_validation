#!/bin/bash
# v16 on the poisoning collection (expressed information under poisoned training labels). Resumable.
cd "$(dirname "$0")"
i=$1; k=$2
python3 -m gm.run --collection poison --mode v16 --families logreg,svm,knn,krr,tree,rf,gbm,mlp --replay results_pmlb --shard $i/$k --out results_v16_poison
for S in 1 2 3 4; do
  python3 -m gm.run --collection poison --mode v16 --families rf,gbm,mlp --replay results_pmlb --seed $S --shard $i/$k --out results_seeds2/v16_poison_s$S
done
echo "QUEUE $i DONE"
