#!/bin/bash
# Tier 3 coverage queue (resumable): double-descent sweep, model zoo (5 seeds), regression (5 seeds).
# Run as: ./runtier3.sh 0 2 & ./runtier3.sh 1 2 &
cd "$(dirname "$0")"
i=$1; k=$2
python3 -m gm.tier3_dd $i/$k
for S in 0 1 2 3 4; do GM_SEED=$S python3 -m gm.tier3_zoo $i/$k; done
for S in 0 1 2 3 4; do GM_SEED=$S python3 -m gm.tier3_reg --shard $i/$k; done
echo "QUEUE $i DONE"
