#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${LP_ROOT:?Set LP_ROOT to the external data directory}"
PYTHON="${PYTHON:-python3}"
THREADS="${THREADS:-16}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMP_THREAD_LIMIT="${OMP_THREAD_LIMIT:-$THREADS}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
run_module() {
    "$PYTHON" -u -m "round15.$1" "${@:2}"
}

case "${1:-}" in
    main)
        for graph in Flickr YouTube GoogleLocal; do
            run_module validation "$graph"
            run_module age "$graph"
            for split in val test; do
                run_module flow "$graph" "$split" --threads "$THREADS"
            done
            run_module audit "$graph"
            run_module experiment "$graph" both
            run_module counts "$graph"
        done
        run_module report
        ;;
    extension)
        for graph in Yelp Taobao WikiLink review coin flight Wikipedia Reddit LastFM UCI Flights; do
            case "$graph" in
                Wikipedia|Reddit|LastFM|UCI|Flights)
                    run_module small "$graph"
                    run_module small_fit "$graph"
                    ;;
                *) run_module extra_inputs "$graph" ;;
            esac
            case "$graph" in
                review|coin)
                    run_module extension "$graph" --job age
                    run_module long "$graph"
                    ;;
                *) run_module extension "$graph" --threads "$THREADS" ;;
            esac
            run_module extra_audit "$graph"
            run_module extended_fit "$graph"
        done
        ;;
    report)
        run_module report --extension
        run_module diagnostics
        run_module visualize
        ;;
    *)
        echo "Usage: $0 {main|extension|report}" >&2
        exit 2
        ;;
esac
