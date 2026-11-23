#!/bin/bash
# Tier 1 coverage queue (resumable): every measure round on the CNN, fixed-loss, label-noise and poisoning collections.
# Run as: ./runtier1.sh 0 2 & ./runtier1.sh 1 2 &
cd "$(dirname "$0")"
i=$1; k=$2
F=logreg,svm,knn,krr,tree,rf,gbm,mlp
STO=rf,gbm,mlp
CFL="--collection cnn --families cnn_fixedloss --datasets fmnist1000,fm5a_n1000,fm_shirt_tshirt_n500,digits --replay results_cnn"
O=results_seeds2
for S in 0 1 2 3 4; do
  if [ $S = 0 ]; then FF=$F; P=""; else FF=$STO; P="$O/"; fi
  sfx () { if [ $S = 0 ]; then echo "results_$1"; else echo "$O/$1_s$S"; fi; }
  # cheap resampling baselines, GDF, prequential, LLC
  python3 -m gm.run --collection noise --mode addon --families $FF --replay results_noise --seed $S --shard $i/$k --out $(sfx addon_noise)
  python3 -m gm.run --collection fixedloss --mode addon --families mlp_fixedloss --replay results_fixedloss --seed $S --shard $i/$k --out $(sfx addon_fixedloss)
  GM_NCFG=30 python3 -m gm.run $CFL --mode addon --seed $S --shard $i/$k --out $(sfx addon_cnn_fixedloss)
  GM_NCFG=30 python3 -m gm.run --collection cnn --mode addon --families cnn --replay results_cnn --seed $S --shard $i/$k --out $(sfx addon_cnn)
  python3 -m gm.run --collection poison --mode addon --families $FF --replay results_pmlb --seed $S --shard $i/$k --out $(sfx addon_poison)
  # measures from the earlier studies
  python3 -m gm.run --collection noise --mode v15 --families $FF --replay results_noise --seed $S --shard $i/$k --out $(sfx v15_noise)
  python3 -m gm.run --collection fixedloss --mode v15 --families mlp_fixedloss --replay results_fixedloss --seed $S --shard $i/$k --out $(sfx v15_fixedloss)
  GM_NCFG=30 python3 -m gm.run $CFL --mode v15 --seed $S --shard $i/$k --out $(sfx v15_cnn_fixedloss)
  python3 -m gm.run --collection poison --mode v15 --families $FF --replay results_pmlb --seed $S --shard $i/$k --out $(sfx v15_poison)
  # excess complexity, change sets, memorisation, valuation
  python3 -m gm.run --collection noise --mode v7 --families $FF --replay results_noise --seed $S --shard $i/$k --out $(sfx v7_noise)
  python3 -m gm.run --collection fixedloss --mode v7 --families mlp_fixedloss --replay results_fixedloss --seed $S --shard $i/$k --out $(sfx v7_fixedloss)
  GM_NCFG=30 python3 -m gm.run $CFL --mode v7 --seed $S --shard $i/$k --out $(sfx v7_cnn_fixedloss)
  GM_NCFG=30 python3 -m gm.run --collection cnn --mode v7 --families cnn --replay results_cnn --seed $S --shard $i/$k --out $(sfx v7_cnn_full)
  python3 -m gm.run --collection poison --mode v7 --families $FF --replay results_pmlb --seed $S --shard $i/$k --out $(sfx v7_poison)
  # core measures missing on the poisoned data (network norms/flatness, training dynamics, kernel/SVM specifics)
  if [ $S = 0 ]; then PF=logreg,svm,knn,krr,mlp; else PF=mlp; fi
  python3 -m gm.run --collection poison --mode old --families $PF --replay results_pmlb --seed $S --shard $i/$k --out $(sfx poison_full)
done
echo "QUEUE $i DONE"
