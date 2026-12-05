from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
CAMP=HERE.parent;RUNS=CAMP.parent;ROOT=RUNS.parent
AREA=CAMP/'area-development';CORPUS=RUNS/'go2-gs-corpus-v1';PUB=RUNS/'go2-published-baselines.uqFOEQkd'
sys.path[:0]=[str(PUB),str(ROOT/'control_gs'),str(ROOT)]
from published import DeepGyro,gyro_maps
from photon_restore import filter_rgb
from model import Student
IDS=np.arange(7,150,15)
SEEDS=(71103,71104)
MODES=('rgb','gyro','distilled')
H,W=216,384
def read(p):return json.loads(p.read_text())
def save(p,data):
    tmp=p.with_suffix('.partial')
    tmp.write_text(json.dumps(data,indent=1,allow_nan=False)+'\n')
    tmp.replace(p)
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def fingerprint(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def routes(split):
    rows=[r['clip_id'] for r in read(CORPUS/'design.json')['clips'] if r['split']==split]
    assert rows==[f'{i:02d}' for i in (range(1,41) if split=='train' else range(41,51))]
    return rows
def teacher():
    asset=PUB/'DeepGyro.hdf5';expected=read(PUB/'comparisons.json')['provenance']['weights_sha256'][asset.name]
    assert digest(asset)==expected
    return DeepGyro(asset).eval().to(memory_format=torch.channels_last)
def frames_and_guide(key):
    with np.load(AREA/'frames'/f'{key}.npz') as z:
        np.testing.assert_array_equal(z['frame_id'],IDS)
        raw,sharp=z['noisy'],z['sharp']
        assert raw.dtype==sharp.dtype==np.uint8 and raw.shape==sharp.shape==(10,H,W,3)
    rec=record(key)
    maps=field(rec)
    return raw,sharp,maps
def record(key):
    with np.load(CORPUS/'motion'/f'{key}.npz') as z:
        t=z['time_s'].copy();w=z['imu'][:,:3][:,[1,2,0]]*np.array([-1.,-1.,1.]);centers=z['reference_s'][IDS]
    return dict(reference_s=centers,gs_ready=centers+.010,live_measured=t,live_delivered=t,live_imu=w)
def field(rec):return gyro_maps(rec,'live','gs',(.020,0.),(H,W))
def photon(x):return filter_rgb(x,1000,20)
def tensor(x):
    return torch.from_numpy(np.ascontiguousarray(x)).permute(0,3,1,2).float()/255.
def published_tensors(raw,gyro):
    return torch.cat((tensor(raw),torch.from_numpy(gyro).float()/255),dim=1).contiguous(memory_format=torch.channels_last)
def guide_tensor(x):
    return ((torch.from_numpy(np.ascontiguousarray(x)).permute(0,3,1,2).float()-128)/8).clamp(-4.,4.)
def uint8(x):
    return torch.round(x.clamp(0,1)*255).byte().permute(0,2,3,1).contiguous().numpy()
