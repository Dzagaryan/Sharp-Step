"""Фотонная сверка кадра, независимый настоящий трек, физический материал и мотор."""
import importlib.util,json,sys
from pathlib import Path
from unittest.mock import patch
import cv2
from abi import backend
H=Path(__file__).resolve().parent
P=H.parent/'north-star-ready-point-prospective-v1'
s=importlib.util.spec_from_file_location('previous_physical_score',P/'score.py');p=importlib.util.module_from_spec(s);s.loader.exec_module(p)
D=json.loads((H/'design.json').read_text())
def score(route,arm):
    with patch.multiple(p,H=H,D=D),backend(arm):return p.score(route,arm)
if __name__=='__main__':
    cv2.setNumThreads(1);route,arm,folder=sys.argv[1:];dst=Path(folder);dst.mkdir(parents=True,exist_ok=True)
    (dst/f'{route}-{arm}.json').write_text(json.dumps(score(route,arm),sort_keys=True,allow_nan=False)+'\n')
