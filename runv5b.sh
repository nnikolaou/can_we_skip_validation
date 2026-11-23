#!/bin/bash
cd "$(dirname "$0")"
i=$1; k=$2
python3 -m gm.run --collection large --mode fidelity --families logreg,svm,knn,krr,tree,rf,gbm,mlp --replay results_large --shard $i/$k --out results_fidelity_large
echo "QUEUEB $i DONE"
