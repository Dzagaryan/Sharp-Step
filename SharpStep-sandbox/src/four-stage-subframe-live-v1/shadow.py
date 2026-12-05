"""Recompute every photon sample, digital ADC14 value, warp and POST from logged physics."""
from pathlib import Path
import importlib.util
import json
import sys
H=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('row_shadow',H.parent/'four-stage-row-ready-live-v1/shadow.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
module.H=module.bench.LIVE=H
module.bench.D=json.loads((H/'design.json').read_text())
if __name__=='__main__':
    if len(sys.argv)>1:
        H=Path(sys.argv[1]).resolve()
        module.H=module.bench.LIVE=H
        module.bench.D=json.loads((H/'design.json').read_text())
    module.main()
