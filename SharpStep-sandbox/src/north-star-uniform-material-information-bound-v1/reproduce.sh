#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum --quiet -c registration.sha256
python3 bound.py
python3 verify.py > verification.json
python3 report.py
sha256sum --quiet -c prediction.sha256
