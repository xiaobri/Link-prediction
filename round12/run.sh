#!/usr/bin/env bash
# Requires the round 11 panels and original frozen transfer Rank checkpoints.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python3}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${GPU:-0}"
export OMP_THREAD_LIMIT="${OMP_THREAD_LIMIT:-4}" OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
run_stage() {
    "$PYTHON" -u -m "$@"
}
case "${1:-all}" in
    all|matrix|online|timing|mixer) STAGE="${1:-all}" ;;
    *) echo 'Usage: round12/run.sh [all|matrix|online|timing|mixer]' >&2; exit 1 ;;
esac
if [[ "$STAGE" == all || "$STAGE" == matrix ]]; then
    run_stage round12.prepare Flickr YouTube
    for PROTOCOL in single transfer; do
        TARGETS=(review coin flight)
        if [[ "$PROTOCOL" == single ]]; then
            TARGETS=(Flickr YouTube)
        fi
        run_stage round11.train "$PROTOCOL" "${TARGETS[@]}" --extra --smoke
        run_stage round11.evaluate "$PROTOCOL" "${TARGETS[@]}" --extra --smoke
        run_stage round11.train "$PROTOCOL" "${TARGETS[@]}" --extra --resume
        run_stage round11.verify "$PROTOCOL" "${TARGETS[@]}" --extra
        run_stage round11.evaluate "$PROTOCOL" "${TARGETS[@]}" --extra
        run_stage round12.report "$PROTOCOL"
    done
fi
if [[ "$STAGE" == all || "$STAGE" == online ]]; then
    run_stage round12.scaler review coin flight
    run_stage round12.audit review coin flight
    run_stage round12.online review coin flight --smoke
    run_stage round12.online review coin flight
    run_stage round12.report online
fi
if [[ "$STAGE" == all || "$STAGE" == timing ]]; then
    run_stage round12.timing Flickr YouTube
fi
if [[ "$STAGE" == all || "$STAGE" == mixer ]]; then
    run_stage round12.neighbors
    run_stage round12.mixer smoke
    run_stage round12.mixer train
    run_stage round12.mixer evaluate
    run_stage round12.report mixer
fi
