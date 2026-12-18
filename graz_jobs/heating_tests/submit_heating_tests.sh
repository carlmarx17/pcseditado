#!/bin/bash
# Submit the numerical-heating tests to the Graz cluster.
#   ./submit_heating_tests.sh            # all: R A B C D E F
#   ./submit_heating_tests.sh A D        # only some
# Ranks are chosen so that every test takes about the same wall time
# (one patch per rank; ~24 h at the per-core speed measured on COSMA7).
set -euo pipefail
cd "$(dirname "$0")"

declare -A RANKS=([R]=36 [A]=36 [B]=72 [C]=144 [D]=144 [E]=36 [F]=18)
TESTS=("$@")
[ ${#TESTS[@]} -eq 0 ] && TESTS=(R A B C D E F)

for t in "${TESTS[@]}"; do
  n=${RANKS[$t]:?unknown test $t}
  sbatch -J "heat_$t" -n "$n" --export=ALL,TEST="$t" heating_test.sbatch
done
