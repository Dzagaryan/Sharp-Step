import importlib.util
import json
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
PREV=HERE.parent/'live-prototype'
spec=importlib.util.spec_from_file_location('verify_native',PREV/'summarize.py')
s=importlib.util.module_from_spec(spec);spec.loader.exec_module(s)
if __name__=='__main__':
    for name in sys.argv[1:]:
        s.HERE=HERE/name
        d={m:s.summ(m) for m in ['Photon','C','Accelerated']}
        intg=json.loads((s.HERE/'Accelerated/vision/integration.json').read_text())
        d['Accelerated']['tiles']=[r['selected_tiles'] for r in intg['decodes']]
        (s.HERE/'summary.json').write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
