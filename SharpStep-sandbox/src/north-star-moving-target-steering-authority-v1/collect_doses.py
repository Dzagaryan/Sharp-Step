from pathlib import Path
import importlib.util
import json
import subprocess

ROOT=Path(__file__).resolve().parent
WIDE=ROOT.parent/'north-star-moving-target-wide-dev-v1'
spec=importlib.util.spec_from_file_location('wide_collection',WIDE/'collect.py')
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
base.ROOT=ROOT
subprocess.run(['sha256sum','--quiet','-c','dose-protocol.sha256'],cwd=ROOT,check=True)
base.lane(json.loads((ROOT/'design.json').read_text())['assignments'],26,'cases')
