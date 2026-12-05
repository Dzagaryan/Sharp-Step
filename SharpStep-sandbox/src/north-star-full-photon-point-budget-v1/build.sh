#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
g++ -std=c++17 -O3 -march=native -ffp-contract=off -fno-math-errno -fopenmp -fPIC -shared bands.cpp ../north-star-readout-bench-v1/filter.cpp -o bands.so
