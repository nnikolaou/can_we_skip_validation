#!/bin/bash
# v8 queue: no-refit scenario + measure hyperparameter grids (resumable); run as: ./runv8.sh 0 2 & ./runv8.sh 1 2 &
cd "$(dirname "$0")"
i=$1; k=$2
F=logreg,svm,knn,krr,tree,rf,gbm,mlp
python3 -m gm.run --collection pmlb --mode v8 --families $F --replay results_pmlb --shard $i/$k --out results_v8
python3 -m gm.run --collection external --mode v8 --families $F --replay results_external --shard $i/$k --out results_v8
python3 -m gm.run --mode v8 --families $F --exclude fmnist3000,fmnist1000 --replay results --shard $i/$k --out results_v8
echo "QUEUE $i DONE"
