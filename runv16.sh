#!/bin/bash
# v16 queue: expressed information V (GLMC/TMLR paper) and its consensus extension (resumable).
# Run as: ./runv16.sh 0 2 & ./runv16.sh 1 2 &
cd "$(dirname "$0")"
i=$1; k=$2
F=logreg,svm,knn,krr,tree,rf,gbm,mlp
STO=rf,gbm,mlp
O=results_seeds2
python3 -m gm.run --collection pmlb --mode v16 --families $F --replay results_pmlb --shard $i/$k --out results_v16
python3 -m gm.run --collection external --mode v16 --families $F --replay results_external --shard $i/$k --out results_v16
python3 -m gm.run --mode v16 --families $F,cnn --exclude fmnist3000 --replay results --shard $i/$k --out results_v16
python3 -m gm.run --collection fixedloss --mode v16 --families mlp_fixedloss --replay results_fixedloss --shard $i/$k --out results_v16_fixedloss
python3 -m gm.run --collection noise --mode v16 --families $F --replay results_noise --shard $i/$k --out results_v16_noise
GM_NCFG=30 python3 -m gm.run --collection cnn --mode v16 --families cnn --replay results_cnn --shard $i/$k --out results_v16_cnn
GM_NCFG=30 python3 -m gm.run --collection cnn --mode v16 --families cnn_fixedloss --datasets fmnist1000,fm5a_n1000,fm_shirt_tshirt_n500,digits --replay results_cnn --shard $i/$k --out results_v16_cnn_fixedloss
python3 -m gm.dd_v16 $i/$k
for S in 1 2 3 4; do
  python3 -m gm.run --collection pmlb --mode v16 --families $STO --replay results_pmlb --seed $S --shard $i/$k --out $O/v16_s$S
  python3 -m gm.run --collection external --mode v16 --families $STO --replay results_external --seed $S --shard $i/$k --out $O/v16_s$S
  python3 -m gm.run --mode v16 --families $STO,cnn --exclude fmnist3000 --replay results --seed $S --shard $i/$k --out $O/v16_s$S
  python3 -m gm.run --collection fixedloss --mode v16 --families mlp_fixedloss --replay results_fixedloss --seed $S --shard $i/$k --out $O/v16_fixedloss_s$S
  python3 -m gm.run --collection noise --mode v16 --families $STO --replay results_noise --seed $S --shard $i/$k --out $O/v16_noise_s$S
  GM_NCFG=30 python3 -m gm.run --collection cnn --mode v16 --families cnn --replay results_cnn --seed $S --shard $i/$k --out $O/v16_cnn_s$S
  GM_NCFG=30 python3 -m gm.run --collection cnn --mode v16 --families cnn_fixedloss --datasets fmnist1000,fm5a_n1000,fm_shirt_tshirt_n500,digits --replay results_cnn --seed $S --shard $i/$k --out $O/v16_cnn_fixedloss_s$S
done
echo "QUEUE $i DONE"
