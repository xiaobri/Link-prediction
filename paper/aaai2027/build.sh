#!/usr/bin/env bash
# Build the public preprints, the reading copy and the standalone checklist.
set -euo pipefail
cd "$(dirname "$0")"
if (( $# != 0 )); then
    echo 'Usage: ./build.sh' >&2
    exit 2
fi
OUT="_build/preprint"
mkdir -p "$OUT/figures"
cp aaai2027.sty aaai2027.bst references.bib paper.tex supplement.tex checklist.tex "$OUT/"
cp figures/{share,separation,subgroups,transfer}.pdf "$OUT/figures/"
(
    cd "$OUT"
    for DOC in paper supplement checklist; do
        latexmk -pdf -interaction=nonstopmode -halt-on-error -file-line-error "$DOC.tex"
        if grep -E 'Overfull|Citation .*undefined|Reference .*undefined|There were undefined|Missing character:' "$DOC.log"; then
            echo "Check the LaTeX log for $DOC" >&2
            exit 1
        fi
        pdfinfo "$DOC.pdf" | grep -E '^(Pages|Page size)'
    done
    pdfunite paper.pdf supplement.pdf full.pdf
)
cp "$OUT"/{paper,supplement,checklist,full}.pdf .
