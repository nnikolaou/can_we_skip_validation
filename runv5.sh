#!/bin/bash
# v5 queue; run as: ./runv5.sh 0 2 & ./runv5.sh 1 2 &
cd "$(dirname "$0")"
i=$1; k=$2
F=logreg,svm,knn,krr,tree,rf,gbm,mlp
FNOMLP=logreg,svm,knn,krr,tree,rf,gbm
python3 -m gm.run --collection large --mode fidelity --families $F --replay results_large --shard $i/$k --out results_fidelity_large
GM_NCFG=30 python3 -m gm.run --collection cnn --mode old --families cnn --shard $i/$k --out results_cnn
python3 -m gm.run --collection resplit1 --mode old --families $FNOMLP --replay results_pmlb --shard $i/$k --out results_resplit
python3 -m gm.run --collection resplit2 --mode old --families $FNOMLP --replay results_pmlb --shard $i/$k --out results_resplit
echo "QUEUE $i DONE"
