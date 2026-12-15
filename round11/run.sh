#!/usr/bin/env bash
# Prerequisites and inherited TGB panels are described in README.md.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python3}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${GPU:-0}"
export OMP_THREAD_LIMIT="${OMP_THREAD_LIMIT:-4}" OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
for PROTOCOL in single transfer; do
    TARGETS=(review coin flight)
    if [[ "$PROTOCOL" == single ]]; then
        TARGETS+=(Flickr YouTube)
    fi
    "$PYTHON" -u -m round11.train "$PROTOCOL" "${TARGETS[@]}" --smoke
    "$PYTHON" -u -m round11.evaluate "$PROTOCOL" "${TARGETS[@]}" --smoke
    "$PYTHON" -u -m round11.train "$PROTOCOL" "${TARGETS[@]}" --resume
    "$PYTHON" -u -m round11.verify "$PROTOCOL" "${TARGETS[@]}"
    "$PYTHON" -u -m round11.evaluate "$PROTOCOL" "${TARGETS[@]}"
    "$PYTHON" -u -m round11.report "$PROTOCOL"
done
