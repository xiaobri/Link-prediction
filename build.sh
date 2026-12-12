#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python3}"
INCLUDE=$("$PYTHON" -c 'import sysconfig; print(sysconfig.get_paths()["include"])')
HEADERS=$("$PYTHON" -c 'import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec("torch").origin).parent / "include")')
for MODULE in lexical stream; do
    g++ -std=c++17 -Wall -Wextra -march=native -O3 -fopenmp -ffp-contract=fast -fPIC -shared \
        -fvisibility=hidden -I"$INCLUDE" -I"$HEADERS" "round4/$MODULE.cpp" -o "round4/$MODULE.tmp.so"
    mv "round4/$MODULE.tmp.so" "round4/$MODULE.so"
done
