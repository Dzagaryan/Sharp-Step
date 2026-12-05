from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0,str(BASE/'cfa-restoration'))
from cfa import LEVELS, stream, to8
from evaluate_bank import output
from verify_package import DRIVER
sys.path.insert(0,str(BASE/'fast-restoration'))
from processor import FastRestore,Fixed


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export():
    torch.set_num_threads(1); cv2.setNumThreads(1)
    design = json.loads((HERE/'design.json').read_text())
    folder = HERE/'raw_camera'
    folder.mkdir(exist_ok=True)
    for k in ('__init__.py','runtime.py','history.py','mosaic.py'):
        shutil.copyfile(BASE/'cfa-restoration/raw_camera'/k, folder/k)
    model = FastRestore().eval()
    weight = HERE/'weights/train/y.pt'
    model.load_state_dict(torch.load(weight,map_location='cpu',weights_only=True))
    fixed = Fixed(model,'video').eval().to(memory_format=torch.channels_last)
    x = torch.zeros(1,9,216,384).contiguous(memory_format=torch.channels_last)
    with torch.inference_mode():
        torch.jit.trace(fixed,(x,x[:,6:9],torch.zeros(1,2))).save(str(folder/'weights.pt'))
    meta = dict(train=design['folds']['train'],test=design['folds']['holdout'],model_sha256=sha(weight),
                size=[384,216],read_noise_e=3,pattern='RGGB',black=128,white=3968,source='linearized GrandTour JPEG with software RGGB12')
    (folder/'calibration.json').write_text(json.dumps(meta,indent=1)+'\n')
    doc = (BASE/'cfa-restoration/raw_camera/README.md').read_text().split('Обучение выполнено')[0]
    doc += 'Эта версия дообучена на программных RGGB12 из физических поездок CYN-2, ARC-5, SBB-2 и ALB-3 с независимым испытанием на LEICA-2, PIL-2, LMB-1 и CON-1. Предобучение на 30 траекториях симулятора. Яркость цели здесь происходит из обработанных линейно переотображённых JPEG с исходным движением. Выигрыш на собственных физических фотосайтах промышленной камеры требует отдельного измерения.\n'
    (folder/'README.md').write_text(doc)
    archive = HERE/'sharpstep-camera-trained-rggb-cpu.tar.gz'
    with tarfile.open(archive,'w:gz') as f:
        for path in sorted(folder.iterdir()):
            if path.is_file():
                f.add(path,arcname='raw_camera/'+path.name)
    with tempfile.TemporaryDirectory() as temp_dir:
        temp = Path(temp_dir)
        with tarfile.open(archive) as ar:
            for info in ar:
                q = Path(info.name)
                assert info.isfile() and q.parts[0]=='raw_camera' and not q.is_absolute() and '..' not in q.parts
                dest = temp/q; dest.parent.mkdir(exist_ok=True)
                dest.write_bytes(ar.extractfile(info).read())
        for i,mission in enumerate(sorted(design['folds']['holdout'])):
            start = design['test'][i*3]
            with np.load(HERE/'data/test'/mission/f'{start}.npz') as ar:
                for l,ms in LEVELS:
                    raw = ar[f'raw_{l}']
                    _,aware = stream(to8((raw.astype('f4')-128)*255/3840),l,ms)
                    rgb = output(model,aware,l,ms,'video')
                    np.savez(temp/f'input-{i}-{l}.npz',raw=raw,centers=ar['centers'],settings=[l,ms],expected=rgb)
        code = DRIVER.replace('{0,2}','{10,11}')
        (temp/'driver.py').write_text(code)
        env = dict(os.environ); env.pop('PYTHONPATH',None); env['PYTHONDONTWRITEBYTECODE']='1'
        subprocess.run([sys.executable,'-I',str(temp/'driver.py')],cwd=temp,env=env,check=True)
        results = json.loads((temp/'verification.json').read_text())
    duration = np.array(results.pop('frame_times'))
    assert results['max_lsb']<=1 and results['raw8_identical'] and results['changed']/results['values'] < 1e-4
    assert len(duration)==144 and results['negative_checks']==15
    results.update(frames=len(duration),test_missions=design['folds']['holdout'],sha256=sha(archive),
                   warm_p50_p95_p99_ms=np.percentile(duration[duration[:,1]>0,2],[50,95,99]).tolist())
    (HERE/'portable-results.json').write_text(json.dumps(results,indent=1)+'\n')


if __name__ == '__main__':
    export()
