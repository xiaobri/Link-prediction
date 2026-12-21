#!/usr/bin/env bash
# Score independent seeds in parallel once all seven fits for a new graph exist.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${LP_ROOT:?Set LP_ROOT to the data root}"
PYTHON="${PYTHON:-python3}"
read -r -a DEVICES <<< "${GPUS:-0}"
if [[ $# == 0 || ${#DEVICES[@]} == 0 ]]; then
    echo "Specify new graph names and at least one GPU" >&2
    exit 2
fi
export CUDA_DEVICE_ORDER=PCI_BUS_ID
for GRAPH in "$@"; do
    case "$GRAPH" in
        GoogleLocal|Yelp|Taobao|WikiLink) ;;
        *) echo "Use only the four new TGB-Seq graphs" >&2; exit 2 ;;
    esac
    PIDS=()
    for ((I=0; I<${#DEVICES[@]} && I<5; I++)); do
        SEEDS=()
        for ((S=I; S<5; S+=${#DEVICES[@]})); do SEEDS+=("$S"); done
        CUDA_VISIBLE_DEVICES="${DEVICES[I]}" "$PYTHON" -u -m round13.evaluate "$GRAPH" "${SEEDS[@]}" &
        PIDS+=("$!")
    done
    FAILED=0
    for PID in "${PIDS[@]}"; do wait "$PID" || FAILED=1; done
    if ((FAILED)); then exit 1; fi
    "$PYTHON" -u -m round13.report main "$GRAPH"
done
