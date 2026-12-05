#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
cxx="${CXX:-g++}"
"$cxx" -std=c++17 -O3 -march=native -ffp-contract=off -fno-math-errno -fPIC -shared chroma.cpp -o chroma.so
