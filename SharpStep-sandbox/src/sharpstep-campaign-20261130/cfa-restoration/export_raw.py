from pathlib import Path
import ast
import hashlib
import json
import shutil
import sys
import tarfile
import torch
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
sys.path.insert(0,str(BASE/'fast-restoration'))
from processor import FastRestore,Fixed

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    selection=json.loads((HERE/'selection.json').read_text())
    if selection['compact']!='cfa':
        raise ValueError('RawCamera package implements the CFA-aware selected operator')
    out=HERE/'raw_camera';src=(HERE/'cfa.py').read_text();defs=[]
    for node in ast.parse(src).body:
        if isinstance(node,ast.Assign) and node.targets[0].id in ('SITES','G','H','D') or isinstance(node,ast.FunctionDef) and node.name in ('mhc','to8','filter_planes'):
            defs.append(ast.get_source_segment(src,node))
    assert len(defs)==7
    (out/'mosaic.py').write_text('import cv2\nimport numpy as np\n\n'+'\n\n'.join(defs)+'\n')
    shutil.copyfile(BASE/'fast-restoration/portable/history.py',out/'history.py')
    torch.set_num_threads(1);m=FastRestore().eval();file=HERE/'weights/cfa/step-4000.pt'
    m.load_state_dict(torch.load(file,map_location='cpu',weights_only=True))
    model=Fixed(m,'video').eval().to(memory_format=torch.channels_last)
    x=torch.zeros(1,9,216,384).contiguous(memory_format=torch.channels_last)
    with torch.inference_mode():
        torch.jit.trace(model,(x,x[:,6:9],torch.zeros(1,2))).save(str(out/'weights.pt'))
    (out/'calibration.json').write_text(json.dumps(dict(pattern='RGGB',size=[384,216],read_noise_e=3,model_sha256=sha(file),
        validation_selection_sha256=sha(HERE/'selection.json'),development_worlds=30,validation_worlds=15),indent=1)+'\n')
    with tarfile.open(HERE/'sharpstep-rggb-cpu.tar.gz','w:gz') as f:
        for path in sorted(out.iterdir()):
            if path.is_file():
                f.add(path,arcname='raw_camera/'+path.name)
if __name__=='__main__':
    main()
