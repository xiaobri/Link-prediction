#!/usr/bin/env bash
# Pin the two files per graph. Never regenerate or reorder the test negatives.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="${LP_ROOT:-.}/data/seq"
mkdir -p "$ROOT"
for GRAPH in GoogleLocal Yelp Taobao WikiLink; do
    for NAME in "$GRAPH.csv" "${GRAPH}_test_ns.npy"; do
        if [[ ! -f "$ROOT/$NAME" ]]; then
            curl -fLsS --retry 4 --connect-timeout 20 \
                "https://huggingface.co/datasets/TGB-Seq/$GRAPH/resolve/main/$NAME" \
                -o "$ROOT/$NAME.part"
            mv "$ROOT/$NAME.part" "$ROOT/$NAME"
        fi
        "${PYTHON:-python3}" -c 'import sys; from round13.data import checked; print(checked(sys.argv[1]))' "$NAME"
    done
done
