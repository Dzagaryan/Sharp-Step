#!/bin/bash
set -eu
cd "$(dirname "$0")"
p=/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
dir=$(mktemp -d)
for f in registration execution sources; do sha256sum --quiet -c "$f.sha256"; done
"$p" -B - "$dir" <<'PY'
from pathlib import Path
import sys,register,policy
d=Path(sys.argv[1]);s=policy.dump
policy.dump=lambda _,x:s(d/'choices.json',x)
policy.main()
assert (d/'choices.json').read_bytes()==Path('choices.json').read_bytes()
PY
for rep in canonical repeat; do
  "$p" -B evaluate.py "$dir/$rep" --cpus "${OPTICS_CPUS:-23,25,27,29}"
  "$p" -B aggregate.py "$dir/$rep" "$dir/$rep.json"
  diff -qr canonical/scores "$dir/$rep/scores"
  cmp results.json "$dir/$rep.json"
done
