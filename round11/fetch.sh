#!/usr/bin/env bash
# Fetch only the two public TGB-Seq streams. The preparation step checks SHA-256.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="${LP_ROOT:-.}/data/seq"
mkdir -p "$ROOT"
for GRAPH in Flickr YouTube; do
    for NAME in "$GRAPH.csv" "${GRAPH}_test_ns.npy"; do
        curl -fLsS --retry 3 "https://huggingface.co/datasets/TGB-Seq/$GRAPH/resolve/main/$NAME" \
            -o "$ROOT/$NAME.part"
        mv "$ROOT/$NAME.part" "$ROOT/$NAME"
    done
done
