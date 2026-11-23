#!/bin/bash
cd "$(dirname "$0")"
timeout -s KILL ${1:-560} python3 -m gm.run --shard 0/2 --out results >> run0.log 2>&1 &
timeout -s KILL ${1:-560} python3 -m gm.run --shard 1/2 --out results >> run1.log 2>&1 &
wait
ls results/*.csv | wc -l
