#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python3}"
INCLUDE=$("$PYTHON" -c 'import sysconfig; print(sysconfig.get_paths()["include"])')
HEADERS=$("$PYTHON" -c 'import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec("torch").origin).parent / "include")')
for MODULE in round4/lexical round4/stream round5/history round6/patterns round7/sparse round8/memory round9/paths round10/recency; do
    # Leave recency.py available as the command-line entry point.
    TARGET="$MODULE"
    if [[ "$MODULE" == round10/recency ]]; then
        TARGET=round10/_recency
    fi
    g++ -std=c++17 -Wall -Wextra -march=native -O3 -fopenmp -ffp-contract=fast -fPIC -shared \
        -fvisibility=hidden -I"$INCLUDE" -I"$HEADERS" "$MODULE.cpp" -o "$TARGET.tmp.so"
    mv "$TARGET.tmp.so" "$TARGET.so"
done
PYTHON="$PYTHON" bash round13/count_build.sh
