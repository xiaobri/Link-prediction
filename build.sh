#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python3}"
INCLUDE=$("$PYTHON" -c 'import sysconfig; print(sysconfig.get_paths()["include"])')
HEADERS=$("$PYTHON" -c 'import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec("torch").origin).parent / "include")')
for MODULE in round4/lexical round4/stream round5/history round6/patterns round7/sparse round8/memory round9/paths; do
    g++ -std=c++17 -Wall -Wextra -march=native -O3 -fopenmp -ffp-contract=fast -fPIC -shared \
        -fvisibility=hidden -I"$INCLUDE" -I"$HEADERS" "$MODULE.cpp" -o "$MODULE.tmp.so"
    mv "$MODULE.tmp.so" "$MODULE.so"
done
