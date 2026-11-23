#!/bin/bash
# Tier 2 coverage queue (resumable): later measure rounds on the 40-candidate, covariate-shift and re-split collections.
# Run as: ./runtier2.sh 0 2 & ./runtier2.sh 1 2 &
cd "$(dirname "$0")"
i=$1; k=$2
F=logreg,svm,knn,krr,tree,rf,gbm,mlp
RF=logreg,svm,knn,krr,tree,rf,gbm
O=results_seeds2
for S in 0 1 2 3 4; do
  if [ $S = 0 ]; then FF=$F; FR=$RF; else FF=rf,gbm,mlp; FR=rf,gbm; fi
  sfx () { if [ $S = 0 ]; then echo "results_$1"; else echo "$O/$1_s$S"; fi; }
  for m in addon v16 v15 v7; do
    GM_NCFG=40 python3 -m gm.run --collection large --mode $m --families $FF --replay results_large --seed $S --shard $i/$k --out $(sfx ${m}_large)
    python3 -m gm.run --collection hardshift --mode $m --families $FF --replay results_hardshift --seed $S --shard $i/$k --out $(sfx ${m}_hardshift)
    python3 -m gm.run --collection resplit1 --mode $m --families $FR --replay results_pmlb --seed $S --shard $i/$k --out $(sfx ${m}_resplit)
    python3 -m gm.run --collection resplit2 --mode $m --families $FR --replay results_pmlb --seed $S --shard $i/$k --out $(sfx ${m}_resplit)
  done
done
echo "QUEUE $i DONE"
