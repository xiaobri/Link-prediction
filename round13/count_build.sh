#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python3}"
INCLUDE=$("$PYTHON" -c 'import sysconfig; print(sysconfig.get_paths()["include"])')
HEADERS=$("$PYTHON" -c 'import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec("torch").origin).parent / "include")')
g++ -std=c++17 -Wall -Wextra -O3 -march=native -fopenmp -ffp-contract=off -fPIC -shared \
    -fvisibility=hidden -I"$INCLUDE" -I"$HEADERS" count_native.cpp -o count_native.tmp.so
mv count_native.tmp.so count_native.so
