#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${LP_ROOT:?Set LP_ROOT to the external experiment directory containing runs/round16}"
PYTHON="${PYTHON:-python3}"
THREADS="${THREADS:-16}"
export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMP_WAIT_POLICY=passive OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export OMP_THREAD_LIMIT="$THREADS"
export PYTHONPATH="$LP_ROOT/vendor/TGB:$LP_ROOT/vendor/TGB-Seq${PYTHONPATH:+:$PYTHONPATH}"
SMALL=(UCI Wikipedia LastFM Reddit Flights)
ALL=("${SMALL[@]}" Flickr YouTube GoogleLocal Yelp Taobao WikiLink review coin flight)

run_module() {
    "$PYTHON" -u -m "round17.$1" "${@:2}"
}

stage="${1:-all}"
case "$stage" in
    all|inputs|train|test|report) ;;
    *) echo "Usage: $0 [all|inputs|train|test|report]" >&2; exit 2 ;;
esac
if [[ "$stage" == all || "$stage" == inputs ]]; then
    run_module panels "${ALL[@]}" --threads "$THREADS"
    run_module flow "${ALL[@]}" --threads "$THREADS"
fi
if [[ "$stage" == all || "$stage" == train ]]; then
    run_module train UCI --smoke
    run_module train "${ALL[@]}"
    run_module calibrate "${ALL[@]}"
fi
if [[ "$stage" == all || "$stage" == test ]]; then
    run_module groups "${ALL[@]}"
    run_module small "${SMALL[@]}"
    run_module predict "${ALL[@]}"
    run_module rank "${ALL[@]}" --threads "$THREADS"
fi
if [[ "$stage" == all || "$stage" == report ]]; then
    run_module report --export
    run_module package
fi
