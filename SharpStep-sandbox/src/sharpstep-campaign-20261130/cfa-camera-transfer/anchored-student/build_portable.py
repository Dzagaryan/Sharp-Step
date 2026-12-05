"""Bundle only frozen inference, copying the trained operators verbatim."""
import ast
import gzip
import hashlib
import io
import json
from pathlib import Path
import shutil
import tarfile


HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
DEST = HERE/'portable/camera_residual'
ARCHIVE = HERE/'camera-residual-cpu.tar.gz'


def definitions(path, names):
    text = path.read_text()
    table = {n.name:n for n in ast.parse(text).body if isinstance(n, (ast.ClassDef,ast.FunctionDef))}
    return '\n\n'.join(ast.get_source_segment(text,table[n]) for n in names)


def build():
    record=json.loads((HERE/'fresh/results.json').read_text())
    if not all(record['gates'][k] for k in ('full','lower','pooled')):
        raise SystemExit('The new-window image gates closed.')
    proof=json.loads((HERE/'execution/results.json').read_text())
    if not any(proof['groups'][f'fresh/{q}/optimized']['raw_warm'][1]<=100/3 for q in ('1E','1P','2E','2P')):
        raise SystemExit('No measured budget met the new engineering clock.')
    frozen=json.loads((HERE/'FROZEN.json').read_text())
    if frozen['choice']!='history-3200':
        raise ValueError('This artifact implements the registered history head.')
    DEST.mkdir(parents=True,exist_ok=True)
    (DEST/'raw_camera').mkdir(exist_ok=True)
    for name in ['__init__.py','runtime.py','history.py','mosaic.py','weights.pt']:
        shutil.copyfile(PARENT/'raw_camera'/name,DEST/'raw_camera'/name)
    shutil.copyfile(HERE/'parents/holdout.pt',DEST/'holdout.pt')
    for fold in frozen['folds']:
        src=HERE/'weights'/fold/'3200-history.pt'
        assert frozen['weights'][fold]['history']==hashlib.sha256(src.read_bytes()).hexdigest()
        shutil.copyfile(src,DEST/f'{fold}-residual.pt')
    (DEST/'operator.py').write_text('''from pathlib import Path
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .raw_camera.runtime import RawCamera
from .raw_camera.history import GRID

HERE=Path(__file__).resolve().parent

def parent(fold):
    op=RawCamera()
    if fold=='holdout':
        op.model=torch.jit.load(str(HERE/'holdout.pt'),map_location='cpu').eval()
    return op

'''+definitions(HERE/'core.py',['ObserveFlow','pack','Features','Residual','Stream'])+'\n')
    shutil.copyfile(HERE/'portable_api.py',DEST/'api.py')
    opt=(HERE/'execution/optimized.py').read_text().replace('from core import parent,GRID','from .operator import parent,GRID').replace('from raw_camera.history import History','from .raw_camera.history import History')
    (DEST/'optimized.py').write_text(opt)
    for name in ('fused.cpp','fused.so'):
        shutil.copyfile(HERE/'execution'/name,DEST/name)
    (DEST/'__init__.py').write_text('from .api import CameraResidual, configure_cpu\n')
    (DEST/'README.md').write_text((HERE/'PORTABLE.md').read_text())
    (DEST/'folds.json').write_text(json.dumps(frozen['folds'],indent=2)+'\n')
    files=sorted(p for p in DEST.rglob('*') if p.is_file() and p.name!='SHA256SUMS' and '__pycache__' not in p.parts)
    manifest=DEST/'SHA256SUMS'
    manifest.write_text(''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(DEST)}\n' for p in files))
    temp=ARCHIVE.with_suffix('.tmp')
    with temp.open('wb') as stream,gzip.GzipFile(filename='',mode='wb',fileobj=stream,mtime=0) as zipped,tarfile.open(fileobj=zipped,mode='w') as archive:
        for p in files+[manifest]:
            payload=p.read_bytes()
            info=tarfile.TarInfo('camera_residual/'+str(p.relative_to(DEST)))
            info.size=len(payload);info.mode=0o644;info.mtime=0
            archive.addfile(info,io.BytesIO(payload))
    temp.replace(ARCHIVE)


if __name__=='__main__':
    build()
