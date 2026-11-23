#!/bin/bash
# Remaining experiments on five training seeds (seeds 1-4 added to seed 0) for the stochastic families
# (random forests, gradient boosting, MLPs, CNNs) and for the model zoo, regression and the double-descent sweep.
# Data splits, configurations and the seeds of every measure are unchanged. Resumable. Run: ./runseeds2.sh 0 2 & ./runseeds2.sh 1 2 &
cd "$(dirname "$0")"
i=$1; k=$2; F=rf,gbm,mlp; O=results_seeds2
for S in 1 2 3 4; do
  # main-paper experiments first
  python3 -m gm.run --collection fixedloss --mode old --families mlp_fixedloss --seed $S --shard $i/$k --out $O/fixedloss_s$S
  python3 -m gm.run --collection noise --mode old --families $F --seed $S --shard $i/$k --out $O/noise_s$S
  python3 -m gm.run --mode fidelity --families $F --exclude fmnist3000 --replay results --seed $S --shard $i/$k --out $O/fidelity_s$S
  python3 -m gm.run --collection pmlb --mode fidelity --families $F --replay results_pmlb --seed $S --shard $i/$k --out $O/fidelity_s$S
  python3 -m gm.run --collection pmlb --mode v9 --families $F --replay results_pmlb --seed $S --shard $i/$k --out $O/v9_s$S
  python3 -m gm.run --collection external --mode v9 --families $F --replay results_external --seed $S --shard $i/$k --out $O/v9_s$S
  python3 -m gm.run --mode v9 --families $F --exclude fmnist3000,fmnist1000 --replay results --seed $S --shard $i/$k --out $O/v9_s$S
  python3 -m gm.run --collection poison --mode poison --families $F --replay results_pmlb --seed $S --shard $i/$k --out $O/poison_s$S
done
python3 -m gm.dd_sweep $i/$k
if [ $i -eq 0 ]; then for S in 1 2; do [ -f results_zoo/zoo_s$S.csv ] || (GM_SEED=$S python3 -m gm.zoo run && GM_SEED=$S python3 -m gm.zoo_glmc); done; fi
if [ $i -eq 1 ]; then for S in 3 4; do [ -f results_zoo/zoo_s$S.csv ] || (GM_SEED=$S python3 -m gm.zoo run && GM_SEED=$S python3 -m gm.zoo_glmc); done; fi
for S in 1 2 3 4; do
  python3 -m gm.run --mode full --families $F --datasets fmnist1000,fmnist3000 --replay results --seed $S --shard $i/$k --out results_seeds/orig_s$S
  python3 -m gm.run --mode full --families cnn --replay results --seed $S --shard $i/$k --out results_seeds/orig_s$S
  python3 -m gm.run --collection large --mode fidelity --families $F --replay results_large --seed $S --shard $i/$k --out $O/fidelity_large_s$S
  python3 -m gm.run --collection large --mode fidelity2 --families $F --replay results_large --seed $S --shard $i/$k --out $O/fidelity2_s$S
  GM_NCFG=40 python3 -m gm.run --collection large --mode old --families $F --replay results_large --seed $S --shard $i/$k --out $O/large_s$S
  python3 -m gm.run --collection hardshift --mode old --families $F --replay results_hardshift --seed $S --shard $i/$k --out $O/hardshift_s$S
  GM_SEED=$S python3 -m gm.regression --families rf,gbm,mlp --shard $i/$k --out $O/reg_s$S
  python3 -m gm.run --mode probe --families $F --exclude fmnist3000 --replay results --seed $S --shard $i/$k --out $O/probe_s$S
  python3 -m gm.run --collection pmlb --mode probe --families $F --replay results_pmlb --seed $S --shard $i/$k --out $O/probe_s$S
  python3 -m gm.run --collection resplit1 --mode old --families rf,gbm --replay results_pmlb --seed $S --shard $i/$k --out $O/resplit_s$S
  python3 -m gm.run --collection resplit2 --mode old --families rf,gbm --replay results_pmlb --seed $S --shard $i/$k --out $O/resplit_s$S
done
for S in 1 2 3 4; do
  GM_NCFG=30 python3 -m gm.run --collection cnn --mode old --families cnn --replay results_cnn --seed $S --shard $i/$k --out $O/cnn_s$S
  GM_NCFG=30 python3 -m gm.run --collection cnn --mode old --families cnn_fixedloss --datasets fmnist1000,fm5a_n1000,fm_shirt_tshirt_n500,digits --replay results_cnn --seed $S --shard $i/$k --out $O/cnn_fixedloss_s$S
  GM_V7_LIGHT=1 GM_NCFG=30 python3 -m gm.run --collection cnn --mode v7 --families cnn --replay results_cnn --seed $S --shard $i/$k --out $O/v7_cnn_s$S
done
echo "QUEUE $i DONE"
