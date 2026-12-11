#!/bin/bash
set -euo pipefail
cd /mnt/c/Users/aston/OneDrive/Documents/randomcppcode/ocSTUFF/checards-v4
D=/mnt/c/Users/aston/OneDrive/Documents/randomcppcode/ocSTUFF
rm -rf /tmp/v4p1p2A /tmp/v4p1p2B
ARGS=(--iterations 2 --games-per-iter 2 --sims 20 --train-steps 1 --batch-size 4 --workers 2
      --gate-round-games 2 --gate-max-games 2 --exam-bots none --snapshot-every 1
      --arena-every 1 --arena-games 2 --views all --generator mix --reset-best-on-reject
      --value-search-mix 0.5 --dirichlet-eps 0 --seed 5
      --belief-particles 8 --teacher-omniscient --policy-prune-pct 1
      --playout-cap-cheap 10 --playout-cap-full 20 --playout-cap-full-pct 25)
./bin/checards train --run-dir /tmp/v4p1p2A "${ARGS[@]}" >/tmp/p1p2A.log 2>&1
./bin/checards train --run-dir /tmp/v4p1p2B --segment-iters 1 "${ARGS[@]}" >/tmp/p1p2B1.log 2>&1
./bin/checards train --run-dir /tmp/v4p1p2B "${ARGS[@]}" >/tmp/p1p2B2.log 2>&1
