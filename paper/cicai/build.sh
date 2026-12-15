#!/usr/bin/env bash
# Compile the anonymous main paper and the separately paginated supplement.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p _build/figures
cp paper.tex abstract.tex experiments.tex results.tex transfer.tex supplement.tex seeds.tex \
    references.bib llncs.cls splncs04.bst _build/
cp figures/{pipeline,composition,transfer}.pdf _build/figures/
(
    cd _build
    for DOC in paper supplement; do
        latexmk -pdf -interaction=nonstopmode -halt-on-error -file-line-error "$DOC.tex"
        if grep -E 'Overfull|Citation .*undefined|Reference .*undefined|There were undefined|Missing character:|multiply defined' "$DOC.log"; then
            echo "Check $DOC.log before using the PDF." >&2
            exit 1
        fi
    done
)
python3 check.py
cp _build/{paper,supplement}.pdf .
