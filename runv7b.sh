#!/bin/bash
cd "$(dirname "$0")"
F=logreg,svm,knn,krr,tree,rf,gbm,mlp
python3 -m gm.run --mode v7 --families $F,cnn --datasets $(cat s1_v7.txt) --replay results --out results_v7
GM_V7_LIGHT=1 GM_NCFG=30 python3 -m gm.run --collection cnn --mode v7 --families cnn --replay results_cnn --shard 1/2 --out results_v7_cnn
echo "QUEUE 1b DONE"
