"""Bundle only locked inference operations, full calibration and one *past only* example."""
from causal import *
from sensor import source_data
from experiment import windows
import ast,shutil

def defs(path,names):
    s=path.read_text()
    return '\n\n'.join(ast.get_source_segment(s,n) for n in ast.parse(s).body if getattr(n,'name',None) in names)+'\n'

def main():
    out=H/'portable';out.mkdir(exist_ok=True)
    for name in ('parameters.pkl','FROZEN.json'):shutil.copyfile(H/name,out/name)
    shutil.copyfile(OLD/'landmarks.py',out/'landmarks.py')
    (out/'prediction.py').write_text('import numpy as np\nfrom scipy.spatial.transform import Rotation\nfrom landmarks import stereo,choose,cycle,rigid,backward\n'+defs(OLD/'prediction.py',('gyro','prep')))
    common='''from pathlib import Path
import cv2,numpy as np,hashlib,json,pickle
from scipy.spatial.transform import Rotation as R
from prediction import prep,gyro
from landmarks import project
H=Path(__file__).resolve().parent
LAGS=np.array([0,.010,.020,.040,.080])
'''
    (out/'predictor.py').write_text(common+defs(H/'bank.py',['read'])+defs(H/'sensor.py',['held','feats','exact','designmat','predict'])+defs(H/'experiment.py',['checksum','optic'])+defs(H/'causal.py',['image_features','Predictor']))
    d,_=source_data();_,rig=rigdata();w=windows('test')[0];cut=w['clock']-.0025
    example=dict(left_times=w['t'][:3],right_times=w['rt'][:3],K=rig['K'],P=rig['P'],sign=rig['sign'])
    for side in ['left','right']:
        img=np.load(H/'frames'/f'{side}.npy',mmap_mode='r')
        idx=np.load(H/'frames'/f'{side}-ids.npy')
        example[side]=img[np.searchsorted(idx,w[side][:3])]
    for k,n in [('it','iv'),('st','legs'),('ct','cmd')]:
        mask=(d[k]>=cut-.30)&(d[k]<=cut)
        example[k]=d[k][mask];example[n]=d[n][mask]
    np.savez_compressed(out/'prefix.npz',**example)
    outputs={}
    for h in (20,50):
        with np.load(H/'traces'/str(h)/f"{w['j']}.npz") as r:
            for a in ('sensor','current','stale'):
                for mode in ('angular','pixel'):outputs[f'{h}_{mode}_{a}']=r[f'pred_{mode}_{a}']
    np.savez_compressed(out/'expected_predictions.npz',**outputs)
if __name__=='__main__':main()
