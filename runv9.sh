#!/bin/bash
# v9 queue: candidates trained once on the 80% hold-out split; generic measures + hold-out error (resumable)
cd "$(dirname "$0")"
i=$1; k=$2
F=logreg,svm,knn,krr,tree,rf,gbm,mlp
python3 -m gm.run --collection pmlb --mode v9 --families $F --replay results_pmlb --shard $i/$k --out results_v9
python3 -m gm.run --collection external --mode v9 --families $F --replay results_external --shard $i/$k --out results_v9
python3 -m gm.run --mode v9 --families $F --exclude fmnist3000,fmnist1000 --replay results --shard $i/$k --out results_v9
echo "QUEUE $i DONE"
