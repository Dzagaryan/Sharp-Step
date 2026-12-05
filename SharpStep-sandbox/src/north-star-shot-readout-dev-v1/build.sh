#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
c++ -O3 -std=c++17 -march=native -fno-math-errno -ffp-contract=off -fPIC -shared shot.cpp -o shot.so
