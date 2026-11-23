#!/bin/bash
# v7 queue: new measure families (resumable); run as: ./runv7.sh 0 2 & ./runv7.sh 1 2 &
cd "$(dirname "$0")"
i=$1; k=$2
F=logreg,svm,knn,krr,tree,rf,gbm,mlp
python3 -m gm.run --collection pmlb --mode v7 --families $F --replay results_pmlb --shard $i/$k --out results_v7
python3 -m gm.run --collection external --mode v7 --families $F --replay results_external --shard $i/$k --out results_v7
python3 -m gm.run --mode v7 --families $F,cnn --exclude fmnist3000 --replay results --shard $i/$k --out results_v7
GM_V7_LIGHT=1 GM_NCFG=30 python3 -m gm.run --collection cnn --mode v7 --families cnn --replay results_cnn --shard $i/$k --out results_v7_cnn
echo "QUEUE $i DONE"
