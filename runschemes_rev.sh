#!/bin/bash
# $1 = seeds, $2 = queue id. For each seed: prep, then v10, v9, stack (part A) for both feature sets.
cd "$(dirname "$0")"
for S in $1; do
  [ -f sandbox/f${S}_all/fullfeat.txt ] || python3 -W ignore -m gm.combo_schemes_full prep $S
  for FS in all free; do
    D=sandbox/f${S}_$FS
    for M in v10_analysis v9_analysis stack_analysis; do
      out=$(case $M in v10_analysis) echo v10_tasks.csv;; v9_analysis) echo v9_tasks.csv;; stack_analysis) echo stack_tasks.csv;; esac)
      if [ ! -f $D/analysis/$out.done ]; then
        (cd $D && GM_FEATLIST=$(cat featlist.txt) GM_FULLFEAT=$(cat fullfeat.txt) STACK_SKIP_C=1 GM_LGB_JOBS=1 OMP_NUM_THREADS=1 PYTHONPATH=$PWD python3 -W ignore -m gm.$M > $M.log 2>&1) && touch $D/analysis/$out.done
        echo "$S $FS $M exit $?"
      fi
    done
  done
done
echo "QUEUE $2 DONE"
