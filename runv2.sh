#!/bin/bash
# v2 experiment queue; run as: ./runv2.sh 0 2 & ./runv2.sh 1 2 &   (one per core)
cd "$(dirname "$0")"
i=$1; k=$2; SEED=$((i+1))
ALLF=logreg,svm,knn,krr,tree,rf,gbm,mlp
python3 -m gm.run --collection pmlb --mode full --shard $i/$k --out results_pmlb
python3 -m gm.run --collection original --mode addon --replay results --shard $i/$k --out results_addon
python3 -m gm.run --mode old --families rf,gbm,mlp,tree --exclude fmnist1000,fmnist3000 --replay results --seed $SEED --out results_seed$SEED
python3 -m gm.run --collection noise --mode old --families $ALLF --shard $i/$k --out results_noise
python3 -m gm.run --collection fixedloss --mode old --families mlp_fixedloss --shard $i/$k --out results_fixedloss
echo "QUEUE $i DONE"
