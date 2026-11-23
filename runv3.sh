#!/bin/bash
# v3 experiment queue; run as: ./runv3.sh 0 2 & ./runv3.sh 1 2 &
cd "$(dirname "$0")"
i=$1; k=$2
F=logreg,svm,knn,krr,tree,rf,gbm,mlp
python3 -m gm.run --mode fidelity --families $F --exclude fmnist3000 --replay results --shard $i/$k --out results_fidelity
python3 -m gm.run --collection pmlb --mode fidelity --families $F --replay results_pmlb --shard $i/$k --out results_fidelity
python3 -m gm.regression --shard $i/$k --out results_reg
python3 -m gm.run --collection hardshift --mode old --families $F --shard $i/$k --out results_hardshift
GM_NCFG=40 python3 -m gm.run --collection large --mode old --families $F --shard $i/$k --out results_large
echo "QUEUE $i DONE"
