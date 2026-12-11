#!/bin/bash
set -euo pipefail
cd /mnt/c/Users/aston/OneDrive/Documents/randomcppcode/ocSTUFF/checards-v4
D=/mnt/c/Users/aston/OneDrive/Documents/randomcppcode/ocSTUFF
rm -rf "$D/v4resumeA" "$D/v4resumeB"
ARGS=(--iterations 3 --games-per-iter 4 --sims 50 --train-steps 2 --batch-size 8 --workers 4
      --gate-round-games 2 --gate-max-games 4 --exam-bots none --snapshot-every 1
      --arena-every 1 --arena-games 4 --views all --generator mix --reset-best-on-reject
      --value-search-mix 0.5 --dirichlet-eps 0)
./bin/checards train --run-dir "$D/v4resumeA" "${ARGS[@]}" >/tmp/A.log 2>&1
./bin/checards train --run-dir "$D/v4resumeB" --segment-iters 1 "${ARGS[@]}" >/tmp/B1.log 2>&1
./bin/checards train --run-dir "$D/v4resumeB" "${ARGS[@]}" >/tmp/B2.log 2>&1
echo A; tail -3 /tmp/A.log
echo B1; tail -3 /tmp/B1.log
echo B2; tail -3 /tmp/B2.log
echo ---diff---
diff -rq "$D/v4resumeA" "$D/v4resumeB" || true
