#!/bin/bash
# v4 probe queue (alternative target losses); run as: ./runv4.sh 0 2 & ./runv4.sh 1 2 &
cd "$(dirname "$0")"
i=$1; k=$2
F=logreg,svm,knn,krr,tree,rf,gbm,mlp
python3 -m gm.run --mode probe --families $F --exclude fmnist3000 --replay results --shard $i/$k --out results_probe
python3 -m gm.run --collection pmlb --mode probe --families $F --replay results_pmlb --shard $i/$k --out results_probe
echo "QUEUE $i DONE"
