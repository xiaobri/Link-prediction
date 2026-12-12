#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHON="${PYTHON:-python3}"
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
NAMES=(wikipedia reddit lastfm Enron Amazon_movies Yelp Googlemap_CT Stack_elec Stack_ubuntu GDELT ICEWS1819)
./build.sh
./run_tests.sh
"$PYTHON" -u -m round4.prepare "${NAMES[@]}"
"$PYTHON" -u -m round4.audit "${NAMES[@]}"
"$PYTHON" -u -m round4.check_transitions
./gpu.sh reddit Enron --smoke
./gpu.sh "${NAMES[@]}"
./gpu.sh "${NAMES[@]}" --verify
"$PYTHON" -m round4.report
