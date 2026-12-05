"""Полное повторное построение физической фотографии и её действительного использования."""
import importlib.util
import json
from pathlib import Path
import sys
from unittest.mock import patch
import cv2
H=Path(__file__).resolve().parent
prev=H.parent/'north-star-affine-ready-notify-dev-v1'
s=importlib.util.spec_from_file_location('ready_score',prev/'score.py');ready=importlib.util.module_from_spec(s);s.loader.exec_module(ready)
D=json.loads((H/'design.json').read_text())
def score(rid,arm):
    with patch.multiple(ready,H=H,D=D):
        result=ready.score(rid,arm)
    anchor=result['anchor'];qualified=bool(anchor and anchor['qualified'] and anchor.get('exact_valid'))
    result['initial_qualified']=qualified
    for r in result['rows']:
        for at in ('center','act'):
            r['legacy_'+at+'_error_px']=r[at+'_error_px']
            if not qualified or r[at+'_analytic_truth'] is None:
                r[at+'_truth']=r[at+'_error_px']=r[at+'_aim_error_deg']=None
    file=H/'cases'/(rid+'-'+arm)/'assigned-ray-witness.json'
    result['physical_ray']=json.loads(file.read_text())
    return result
if __name__=='__main__':
    cv2.setNumThreads(1)
    rid,arm,folder=sys.argv[1:]
    out=Path(folder);out.mkdir(exist_ok=True,parents=True)
    (out/f'{rid}-{arm}.json').write_text(json.dumps(score(rid,arm),sort_keys=True,allow_nan=False)+'\n')
