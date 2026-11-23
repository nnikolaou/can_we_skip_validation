#!/bin/bash
# rerun v9 + stack (part A) in the full-measure sandboxes with no-refit features = full-data measures
cd "$(dirname "$0")"
for S in $1; do for FS in free all; do
  D=sandbox/f${S}_$FS
  mkdir -p $D/analysis_prev_norefit; cp -n $D/analysis/v9_* $D/analysis/stack_* $D/analysis_prev_norefit/ 2>/dev/null
  for M in v9_analysis stack_analysis; do
    out=$(case $M in v9_analysis) echo v9_tasks.csv;; stack_analysis) echo stack_tasks.csv;; esac)
    if [ ! -f $D/analysis/$out.nrdone ]; then
      (cd $D && GM_NOREFIT_FULLMEAS=1 GM_FEATLIST=$(cat featlist.txt) GM_FULLFEAT=$(cat fullfeat.txt) STACK_SKIP_C=1 GM_LGB_JOBS=1 OMP_NUM_THREADS=1 PYTHONPATH=$PWD python3 -W ignore -m gm.$M > $M.nr.log 2>&1) && touch $D/analysis/$out.nrdone
      echo "$S $FS $M exit $?"
    fi
  done
done; done
echo "NR QUEUE $2 DONE"
