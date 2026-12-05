from model import *
import shutil,ast
def defs(path,names):
    s=path.read_text();return '\n\n'.join(ast.get_source_segment(s,n) for n in ast.parse(s).body if getattr(n,'name',None) in names)+'\n'
def main():
    dst=OUT/'portable';dst.mkdir(exist_ok=True)
    for k in ('parameters.pkl','FROZEN.json'):shutil.copyfile(OUT/k,dst/k)
    code='''from pathlib import Path
import cv2,numpy as np,pickle,json,hashlib
from scipy.spatial.transform import Rotation
R=Rotation
OUT=Path(__file__).resolve().parent
ORB=cv2.ORB_create(nfeatures=1600,nlevels=7,fastThreshold=12)
LAGS=np.array([0,.010,.020,.040,.080])
'''
    code+=defs(BASE/'bank.py',['read'])+defs(BASE/'experiment.py',['checksum'])+defs(BASE/'sensor.py',['held','feats','designmat','predict'])
    code+=defs(BASE.parent/'physical-target-at-time/landmarks.py',['features','project'])+defs(BASE.parent/'physical-target-at-time/prediction.py',['gyro'])
    code+=defs(HERE/'shared.py',['bearings','rotmap','lkpair','observed','restrict','spatial','base'])+defs(OUT/'common.py',['assign_fast'])+defs(OUT/'model.py',['ResidualScorer'])
    (dst/'predictor.py').write_text(code)
    d,K=source_data();arch=archive();w=windows('val')[0];im=images(w,arch);T=w['clock'];cut=T-.0025
    exam=dict(old=im[0][0],current=im[1][0],K=K,t0=w['t'][1],t=w['t'][2],T=T)
    for c,v in [('it','iv'),('st','legs'),('ct','cmd')]:
        a,b=np.searchsorted(d[c],[cut-.35,cut],side='right');exam[c]=d[c][a:b];exam[v]=d[v][a:b]
    np.savez_compressed(dst/'prefix.npz',**exam);shutil.copyfile(OUT/'replay/val'/f"{w['j']}.npz",dst/'expected-sink.npz')
if __name__=='__main__':main()
