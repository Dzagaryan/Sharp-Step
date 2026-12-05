#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum --quiet -c completed.sha256
sha256sum --quiet -c sources.sha256
sha256sum --quiet -c inputs.sha256
sha256sum --quiet -c implementation.sha256
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
analysis_py="${SHARPSTEP_ANALYSIS_PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}"
out="${1:-$(mktemp -d /tmp/sharpstep-radiance.XXXXXXXX)}"
"$analysis_py" - "$out" <<'PY'
from pathlib import Path
import json,sys
import bench
directory=Path(sys.argv[1]).resolve()
assert directory != bench.HERE and not (directory/'timings.csv').exists()
directory.mkdir(parents=True,exist_ok=True)
original=bench.HERE
bench.HERE=directory
bench.main()
assert (directory/'equivalence.json').read_bytes()==(original/'equivalence.json').read_bytes()
report=json.loads((directory/'results.json').read_text())
assert report['criteria']['all_bit_exact'] and report['trials']==768
print(directory)
PY
