#!/bin/bash
# v15 queue: measures from the earlier comprehensive studies (resumable); run as: ./runv15.sh 0 2 & ./runv15.sh 1 2 &
cd "$(dirname "$0")"
i=$1; k=$2
F=logreg,svm,knn,krr,tree,rf,gbm,mlp
STO=rf,gbm,mlp
python3 -m gm.run --collection pmlb --mode v15 --families $F --replay results_pmlb --shard $i/$k --out results_v15
python3 -m gm.run --collection external --mode v15 --families $F --replay results_external --shard $i/$k --out results_v15
python3 -m gm.run --mode v15 --families $F,cnn --exclude fmnist3000 --replay results --shard $i/$k --out results_v15
GM_NCFG=30 python3 -m gm.run --collection cnn --mode v15 --families cnn --replay results_cnn --shard $i/$k --out results_v15_cnn
for S in 1 2 3 4; do
  python3 -m gm.run --collection pmlb --mode v15 --families $STO --replay results_pmlb --seed $S --shard $i/$k --out results_seeds2/v15_s$S
  python3 -m gm.run --collection external --mode v15 --families $STO --replay results_external --seed $S --shard $i/$k --out results_seeds2/v15_s$S
  python3 -m gm.run --mode v15 --families $STO,cnn --exclude fmnist3000 --replay results --seed $S --shard $i/$k --out results_seeds2/v15_s$S
  GM_NCFG=30 python3 -m gm.run --collection cnn --mode v15 --families cnn --replay results_cnn --seed $S --shard $i/$k --out results_seeds2/v15_cnn_s$S
done
echo "QUEUE $i DONE"
