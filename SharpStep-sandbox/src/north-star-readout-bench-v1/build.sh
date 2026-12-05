#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
g++ -std=c++17 -O3 -march=native -ffp-contract=off -fno-math-errno -fPIC -shared filter.cpp -o filter.so
