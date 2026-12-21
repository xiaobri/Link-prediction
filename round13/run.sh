#!/usr/bin/env bash
# Train independent jobs, then verify the final checkpoints on all candidates.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${LP_ROOT:?Set LP_ROOT to the data root}"
PYTHON="${PYTHON:-python3}"
read -r -a DEVICES <<< "${GPUS:-0}"
if (( ${#DEVICES[@]} < 1 )); then exit 2; fi
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${DEVICES[0]}"
SEEDS=(0 1 2 3 4)
run_fits() {
    local name=$1 kind=$2 i m failed=0
    local -a flags=() models=(sum8 mean8) pids=()
    case "$kind" in
      extra) models=(base sum8 pooled rerank fixed paths mean8) ;;
      local) models=(fixed sum8 mean8); flags=(--local) ;;
      original) ;;
      *) exit 2 ;;
    esac
    for ((i=0; i<${#DEVICES[@]} && i<${#models[@]}; i++)); do
        (
            export CUDA_VISIBLE_DEVICES="${DEVICES[i]}"
            for ((m=i; m<${#models[@]}; m+=${#DEVICES[@]})); do
                "$PYTHON" -m round13.train "$name" "${models[m]}" 0 --smoke "${flags[@]}"
                "$PYTHON" -m round13.train "$name" "${models[m]}" "${SEEDS[@]}" "${flags[@]}"
            done
        ) &
        pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
    if ((failed)); then exit 1; fi
    "$PYTHON" -m round13.evaluate "$name" 0 --smoke "${flags[@]}"
}
if [[ $# == 0 ]]; then set -- Flickr YouTube GoogleLocal Yelp Taobao WikiLink review coin flight; fi
for GRAPH in "$@"; do
    case "$GRAPH" in
      GoogleLocal|Yelp|Taobao|WikiLink)
        run_fits "$GRAPH" extra
        ./round13/evaluate.sh "$GRAPH"
        ;;
      Flickr|YouTube|review|coin|flight)
        run_fits "$GRAPH" original
        "$PYTHON" -m round13.evaluate "$GRAPH" "${SEEDS[@]}"
        "$PYTHON" -m round13.report main "$GRAPH"
        if [[ $GRAPH == Flickr || $GRAPH == YouTube ]]; then
            "$PYTHON" -m round13.timing "$GRAPH"
            "$PYTHON" -m round13.host_timing "$GRAPH"
        else
            run_fits "$GRAPH" local
            "$PYTHON" -m round13.evaluate "$GRAPH" "${SEEDS[@]}" --local
            "$PYTHON" -m round13.report local "$GRAPH"
            "$PYTHON" -m round13.online "$GRAPH" "${SEEDS[@]}"
            "$PYTHON" -m round13.report online "$GRAPH"
        fi
        ;;
      *) echo "Unknown graph $GRAPH" >&2; exit 2 ;;
    esac
done
