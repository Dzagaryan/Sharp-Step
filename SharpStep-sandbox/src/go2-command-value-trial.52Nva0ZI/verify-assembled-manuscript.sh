#!/usr/bin/env bash
set -euo pipefail
trial=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
stand=$(cd -- "$trial/../.." && pwd -P)
optical="$stand/runs/go2-shutter-headroom-confirm.pawqFYiL"
tex_area="$stand/cache/sharpstep-tectonic-0.17.0"
exec > "$trial/paper-build.log" 2>&1
test -s "$trial/combined-release-audit.json"
proof="$trial/paper"
mkdir -p "$proof"
python3 -B - "$trial/release" "$optical/release" "$trial/timing-sensitivity/release" "$proof" <<'PY'
from pathlib import Path
import sys
import zipfile

nominal, optical, timing, output = map(Path, sys.argv[1:])
root = 'SharpStep-Go2-command-value/'
files = {}
with zipfile.ZipFile(nominal / 'SharpStep-Go2-command-value-core.zip') as base:
    paths = ['abstract-result.generated.tex', 'results.generated.tex']
    paths.extend(name.removeprefix(root) for name in base.namelist()
                 if name.startswith(root + 'figures/') and name.endswith('.pdf'))
    files.update({name: base.read(root + name) for name in paths})
    template = base.read(root + 'analysis/command_value_manuscript.tex').decode('utf-8')
with zipfile.ZipFile(optical / 'SharpStep-Go2-command-value-optical-core.zip') as companion:
    for name in ('optical/results.generated.tex','optical/figures/optical-headroom.pdf'):
        files[name] = companion.read(root + name)
timing_table = 'timing-sensitivity/results.generated.tex'
with zipfile.ZipFile(timing / 'SharpStep-Go2-command-value-timing-sensitivity.zip') as supplement:
    files[timing_table] = supplement.read(root + timing_table)
anchor = r'\IfFileExists{optical/results.generated.tex}{\input{optical/results.generated.tex}}{}'
if template.count(anchor) != 1:
    raise ValueError('Cannot locate the optical subsection in the archived manuscript template')
files['command-value-paper.tex'] = template.replace(anchor, anchor + '\n' + rf'\input{{{timing_table}}}').encode('utf-8')
for name, data in files.items():
    destination = output / name
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(data)
source_zip = output / 'SharpStep-Go2-command-value-paper-source.zip'
temporary = source_zip.with_suffix('.zip.partial')
with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
    for name, data in sorted(files.items()):
        archive.writestr(name, data)
    archive.writestr('README.txt', 'Compile the article using tectonic command-value-paper.tex from this directory.\n'
                     'Соберите статью командой tectonic command-value-paper.tex из этой папки.\n')
with zipfile.ZipFile(temporary) as archive:
    if archive.testzip() is not None or any(archive.read(name) != data for name, data in files.items()):
        raise ValueError('The article source archive failed its extraction check')
temporary.replace(source_zip)
PY
cd -- "$proof"
TECTONIC_CACHE_DIR="$tex_area/resource-cache" TECTONIC_UNTRUSTED_MODE=1 "$tex_area/tectonic" --only-cached --keep-logs command-value-paper.tex
if rg -n 'Overfull|Undefined|LaTeX Error' command-value-paper.log; then exit 3; fi
pdfinfo command-value-paper.pdf | rg 'Pages|Page size'
pdftotext -layout command-value-paper.pdf command-value-paper.proof.txt
rg -q 'Preregistered tracking and latency test' command-value-paper.proof.txt
rg -q 'Sensitivity to the IMU stream' command-value-paper.proof.txt
rg -q 'Supplementary optical comparison' command-value-paper.proof.txt
rg -q 'Sensitivity to timing order' command-value-paper.proof.txt
rg -q 'Illustrative turn-onset frame' command-value-paper.proof.txt
sha256sum command-value-paper.tex command-value-paper.pdf SharpStep-Go2-command-value-paper-source.zip > SHA256SUMS
printf 'Verified the assembled paper and its included results from the published archives.\n'
