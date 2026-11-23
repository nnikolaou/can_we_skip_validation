#!/bin/bash
# v6 queue (resumable); run as: ./runv6.sh 0 2 & ./runv6.sh 1 2 &
cd "$(dirname "$0")"
i=$1; k=$2
F=logreg,svm,knn,krr,tree,rf,gbm,mlp
python3 -m gm.run --collection external --mode full --families $F --shard $i/$k --out results_external
python3 -m gm.run --collection large --mode fidelity2 --families $F --replay results_large --shard $i/$k --out results_fidelity2
GM_NCFG=30 python3 -m gm.run --collection cnn --mode old --families cnn_fixedloss --datasets fmnist1000,fm5a_n1000,fm_shirt_tshirt_n500,digits --replay results_cnn --shard $i/$k --out results_cnn_fixedloss
echo "QUEUE $i DONE"
