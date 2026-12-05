"""Generate a self-contained, deterministic source archive without the campaign checkout."""
from pathlib import Path
import ast,io,tarfile,gzip,hashlib
HERE=Path(__file__).resolve().parent
LEARN=HERE.parent
CAMPAIGN=LEARN.parent.parent
ROOTRUNTIME=LEARN.parent/'runtime'
RAW=CAMPAIGN/'cfa-restoration/raw_camera'
def block(source,names):
    text=source.read_text();tree=ast.parse(text)
    return '\n\n'.join(ast.get_source_segment(text,n) for n in tree.body if getattr(n,'name',None) in names)+'\n'
def bundle():
    files={}
    for path in ('camera.py','publish.py','kernels.cpp'):files[path]=(ROOTRUNTIME/path).read_bytes()
    for path in ('__init__.py','runtime.py','history.py','mosaic.py','weights.pt','calibration.json'):
        files['raw_camera/'+path]=(RAW/path).read_bytes()
    for name in ('rgb','base_refit'):files['weights/'+name+'.pt']=(LEARN/'models'/f'{name}.pt').read_bytes()
    for name in ('feature.cpp','DEPLOY.md'):files[name]=(HERE/name).read_bytes()
    files['FROZEN.json']=(LEARN/'FROZEN.json').read_bytes()
    source=(HERE/'engine.py').read_text()
    start=source.index('LEARN=HERE.parent');end=source.index('import camera as ca',start)
    source=source[:start]+'from components import Residual,visual,Detail\n'+source[end:];source=source.replace("LEARN/'models'","HERE/'weights'")
    files['engine.py']=source.encode()
    comp='import cv2,numpy as np,torch\nfrom torch import nn\nimport torch.nn.functional as F\nfrom raw_camera.mosaic import mhc,filter_planes,to8\nfrom raw_camera.history import GRID\n'
    comp+=block(LEARN/'scorer.py',{'Residual'})
    comp+=block(LEARN.parent/'fuse.py',{'warp','inside','estimate'}).replace('def estimate(','def visual(')
    comp+=block(CAMPAIGN/'temporal-restoration/filters.py',{'normalized'})
    comp+=block(CAMPAIGN/'task-aware-restoration/preserve_photon_luminance.py',{'restore_color','preserve_photon_luminance'})
    comp+=block(LEARN/'fast_simple.py',{'Detail'}).replace("FILT['normalized']", 'normalized').replace('ev.previous.restore_color(', 'restore_color(')
    files['components.py']=comp.encode()
    files['SHA256SUMS']=''.join(f'{hashlib.sha256(v).hexdigest()}  {k}\n' for k,v in sorted(files.items())).encode()
    out=HERE/'sharpstep-registered-rgb.tar.gz'
    with out.open('wb') as file,gzip.GzipFile(filename='',mode='wb',fileobj=file,mtime=0) as zipped,tarfile.open(fileobj=zipped,mode='w') as archive:
        for name,value in sorted(files.items()):
            info=tarfile.TarInfo(name);info.size=len(value);info.mode=0o644;info.mtime=0;archive.addfile(info,io.BytesIO(value))
    print(hashlib.sha256(out.read_bytes()).hexdigest(),out.name)
if __name__=='__main__':bundle()
