#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${LP_ROOT:?Set LP_ROOT to the existing external Round 15 data directory}"
PYTHON="${PYTHON:-python3}"
THREADS="${THREADS:-16}"
export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$LP_ROOT/vendor/TGB:$LP_ROOT/vendor/TGB-Seq${PYTHONPATH:+:$PYTHONPATH}"
OUT="$LP_ROOT/runs/round16"
SMALL=(Wikipedia Reddit LastFM UCI Flights)
PRIMARY=(Flickr YouTube GoogleLocal)
OTHERS=(Yelp Taobao WikiLink review coin flight)
ALL=("${SMALL[@]}" "${PRIMARY[@]}" "${OTHERS[@]}")

run_module() {
    "$PYTHON" -u -m "round16.$1" "${@:2}"
}

prepare_lists() {
    run_module small "${SMALL[@]}"
    run_module protocol "${ALL[@]}"
    run_module audit_candidates
}

score_ppr() {
    run_module cpu "${SMALL[@]}" "${PRIMARY[@]}" --threads "$THREADS"
    run_module flight --threads "$THREADS"
    run_module taobao --threads "$THREADS" --chunk 100
    for graph in review coin; do
        if [[ ! -e "$OUT/$graph/test_flow.npy" ]]; then
            run_module long "$graph" --uniform
        fi
        run_module long_audit "$graph"
    done
    if [[ ! -e "$OUT/coin/paper_flow.npy" ]]; then
        run_module long coin --paper
    fi
    run_module long_audit coin --paper
    if [[ ! -e "$OUT/review/role_flow.npy" ]]; then
        run_module long review --uniform --roles
    fi
    run_module long_audit review --roles
    for graph in Yelp WikiLink; do
        if [[ ! -e "$OUT/$graph/test_flow.npy" ]]; then
            run_module medium "$graph"
        fi
        run_module medium_audit "$graph"
    done
    if [[ ! -e "$OUT/Yelp/paper_flow.npy" ]]; then
        run_module medium Yelp --paper
    fi
    run_module medium_audit Yelp --paper
    run_module snapshots "${SMALL[@]}" "${PRIMARY[@]}" Taobao
    run_module ppr --export
}

score_models() {
    run_module age "${ALL[@]}"
    run_module small_model "${SMALL[@]}"
    for graph in "${PRIMARY[@]}" "${OTHERS[@]}"; do
        if [[ "$graph" == coin ]]; then
            for part in 0 1 2; do
                run_module replay coin --parts 3 --part "$part" --threads "$THREADS"
            done
        else
            run_module replay "$graph" --threads "$THREADS"
        fi
        run_module neural "$graph"
    done
    run_module rank "${ALL[@]}" --threads "$THREADS"
    run_module crosscheck
    run_module report --export
    run_module package
}

case "${1:-all}" in
    candidates) prepare_lists ;;
    ppr) score_ppr ;;
    models) score_models ;;
    report) run_module ppr --export; run_module report --export; run_module package ;;
    all) prepare_lists; score_ppr; score_models ;;
    *) echo "Usage: $0 {candidates|ppr|models|report|all}" >&2; exit 2 ;;
esac
