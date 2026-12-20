#!/bin/bash
# ringlink (auto) vs Gloo, back to back, same containers and shaping.
#   scripts/compare.sh N RATE DELAY MAX_BYTES
# Writes results/cmp_<N>_<RATE>_{ringlink,gloo}.csv
set -euo pipefail
N=$1; RATE=$2; DELAY=$3; MAX=$4
cd "$(dirname "$0")/.."
scripts/cluster.sh "$N" "$RATE" "$DELAY" -- build/ringlink_collective allreduce "$MAX" "results/cmp_${N}_${RATE}_ringlink.csv"
scripts/cluster.sh "$N" "$RATE" "$DELAY" -- python3 bench/gloo_allreduce.py "$MAX" "results/cmp_${N}_${RATE}_gloo.csv"
