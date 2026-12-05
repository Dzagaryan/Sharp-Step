"""Apply the frozen restoration controls to any matching noisy Go2 GS20 exposure."""
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np
import torch
from skimage.metrics import structural_similarity

DIR=Path(__file__).resolve().parent
sys.path.insert(0,str(DIR))
from student_model import Student
from photon_filter import filter_rgb
from firstblind_ref import Restorer,restore as blind_restore
from deepgyro_ref import DeepGyro,gyro_maps
H,W=216,384
def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def namesha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def as_rgb_tensor(img):
    return torch.from_numpy(np.ascontiguousarray(img)).permute(2,0,1).unsqueeze(0).float()/255
def as_rgb_array(t):
    return torch.round(t.clamp(0,1)*255).byte().permute(0,2,3,1).contiguous().numpy()[0]
def read(p):return json.loads(Path(p).read_text())
def stable(p,value):
    p=Path(p);tmp=p.with_suffix('.partial')
    tmp.write_text(json.dumps(value,indent=1,allow_nan=False)+'\n');tmp.replace(p)
def causal_fields(time_s,imu_flu,centers):
    times=np.asarray(time_s,dtype='f8').reshape(-1)
    rates=np.asarray(imu_flu)
    if rates.ndim==3 and rates.shape[0]==1:rates=rates[0]
    centers=np.asarray(centers,dtype='f8').reshape(-1)
    if rates.ndim!=2 or len(rates)!=len(times) or rates.shape[1]<3 or not np.isfinite(rates[:,:3]).all():
        raise ValueError('Expected one time-aligned FLU gyro, radians per second, per native 200 Hz packet')
    if len(times)<2 or np.any(np.diff(times)<=0) or abs(np.median(np.diff(times))-.005)>1e-6:
        raise ValueError('The frozen model requires chronological native 200 Hz IMU samples')
    omega=rates[:,:3][:,[1,2,0]]*np.array([-1.,-1.,1.]);close=centers+.010
    counts=np.searchsorted(times,close+1e-10,side='right')
    if np.any(counts<2):raise ValueError('Two delivered samples are required at each supplied GS20 close')
    data=dict(reference_s=centers,gs_ready=close,live_measured=times,live_delivered=times,live_imu=omega)
    return gyro_maps(data,'live','gs',(.020,0),(H,W)),counts
def metrics(im,ref):
    d=np.square(im.astype('f8')-ref)
    def db(q):return float(-10*np.log10(max(float(q.mean()),1e-14)/255**2))
    return dict(psnr=db(d),crop8=db(d[8:-8,8:-8]),ssim=float(structural_similarity(im,ref,channel_axis=2,data_range=255)),
                mse=float(d.mean()),sse=float(d.sum()),n=int(d.size),rgb_sha256=namesha(im))
class Scorer:
    def __init__(self,teacher_weights=None,threads=3):
        torch.set_num_threads(threads)
        cfg=read(DIR/'FROZEN.json');self.config=cfg
        if teacher_weights is None:
            teacher_weights=os.getenv('SHARPSTEP_DEEPGYRO_WEIGHTS') or DIR.parents[2]/'go2-published-baselines.uqFOEQkd/DeepGyro.hdf5'
        wp=Path(teacher_weights);assert sha(wp)==cfg['deepgyro_sha256']
        self.teacher=DeepGyro(wp).eval().to(memory_format=torch.channels_last)
        self.nets={}
        for name in ('candidate','rgb','first_blind'):
            wp=DIR/(name+'.pt');assert sha(wp)==cfg['weights'][name]['sha256']
            net=Restorer() if name=='first_blind' else Student().to(memory_format=torch.channels_last)
            net.load_state_dict(torch.load(wp,map_location='cpu',weights_only=True),strict=True)
            self.nets[name]=net.eval()
    @torch.inference_mode()
    def predict(self,img,guide,methods=('candidate','rgb','deepgyro','first_blind','photon')):
        if img.shape!=(H,W,3) or img.dtype!=np.uint8 or guide.shape!=(2,H,W) or guide.dtype!=np.uint8:raise ValueError('Wrong GS20 RGB or native guide format')
        outputs={};x=as_rgb_tensor(img)
        p=filter_rgb(img,1000,20) if any(m!='deepgyro' for m in methods) else None
        bg=as_rgb_tensor(p) if p is not None else None
        gg=torch.from_numpy(np.ascontiguousarray(guide)).float().unsqueeze(0)
        for m in methods:
            if m=='photon':outputs[m]=p
            elif m=='deepgyro':
                inp=torch.cat((x,gg/255),1).contiguous(memory_format=torch.channels_last)
                outputs[m]=as_rgb_array(self.teacher(inp))
            elif m=='first_blind':
                pred=blind_restore(self.nets[m],p,np.zeros((5,6),'f4'),.02)
                outputs[m]=np.rint(p.astype('f4')+.5*(pred.astype('f4')-p)).astype('u1')
            elif m in ('rgb','candidate'):
                g=torch.zeros_like(gg) if m=='rgb' else ((gg-128)/8).clamp(-4,4).contiguous(memory_format=torch.channels_last)
                outputs[m]=as_rgb_array(self.nets[m](x,bg,g))
            else:raise ValueError(m)
        return outputs
