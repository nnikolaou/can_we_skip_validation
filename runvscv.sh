#!/bin/bash
cd "$(dirname "$0")"
for S in $1; do D=sandbox/f${S}_free
  [ -f $D/analysis/v9_vs_cv_family.csv.done ] && continue
  (cd $D && GM_FEATLIST=$(cat featlist.txt) GM_FULLFEAT=$(cat fullfeat.txt) GM_LGB_JOBS=1 OMP_NUM_THREADS=1 PYTHONPATH=$PWD timeout 3000 python3 -W ignore -m gm.vscv_analysis > vscv.log 2>&1) && touch $D/analysis/v9_vs_cv_family.csv.done
  echo "$S vscv $?"
done
echo DONE $2
