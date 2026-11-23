#!/bin/bash
# poisoning scenario (resumable): ./runpoison.sh 0 2 & ./runpoison.sh 1 2 &
cd "$(dirname "$0")"
python3 -m gm.run --collection poison --mode poison --families logreg,svm,knn,krr,tree,rf,gbm,mlp --replay results_pmlb --shard $1/$2 --out results_poison
echo "QUEUE $1 DONE"
