#!/bin/bash
set -euo pipefail
cd /mnt/c/Users/aston/OneDrive/Documents/randomcppcode/ocSTUFF/checards-v4
D=/tmp/v4life
rm -rf "$D"
mkdir -p "$D"
COMMON=(--iterations 2 --games-per-iter 2 --sims 20 --batch-size 4 --workers 1
        --gate-round-games 2 --gate-max-games 2 --exam-bots none --snapshot-every 1
        --arena-every 0 --views all --generator mix --reset-best-on-reject
        --value-search-mix 0.5 --dirichlet-eps 0 --seed 77
        --belief-particles 4 --teacher-omniscient --policy-prune-pct 1
        --playout-cap-cheap 10 --playout-cap-full 20 --playout-cap-full-pct 25)

# S1: low learning rate, many steps, no teacher noise.
./bin/checards train --run-dir "$D/s1" "${COMMON[@]}" --lr-e5 20 --train-steps 100 --dirichlet-eps 0 >"$D/s1.log" 2>&1
# S2: reset the teacher to the champion every iteration.
./bin/checards train --run-dir "$D/s2" "${COMMON[@]}" --reset-champion-every-iter >"$D/s2.log" 2>&1
# S3: reset to the best non-vetoed learner after a rejected candidate.
./bin/checards train --run-dir "$D/s3" "${COMMON[@]}" >"$D/s3.log" 2>&1

echo "S1:"; tail -2 "$D/s1.log"
echo "S2:"; tail -2 "$D/s2.log"
echo "S3:"; tail -2 "$D/s3.log"
