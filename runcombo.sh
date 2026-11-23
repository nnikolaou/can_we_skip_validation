#!/bin/bash
cd "$(dirname "$0")"
for S in $1; do [ -f analysis_5seed/combo_full_tasks_s$S.csv ] || COMBO_SEEDS=$S python3 -W ignore -m gm.combo_full >> combo_$2.log 2>&1; done
echo "QUEUE $2 DONE" >> combo_$2.log
