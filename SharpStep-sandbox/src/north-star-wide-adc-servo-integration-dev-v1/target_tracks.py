"""Twelve-frame 3D correspondences attached to the measured translating target."""
import json,sys
from pathlib import Path
import cv2,numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'north-star-wide-adc-servo-optics-v1'))
import score_tracks as tracks
def process(rid):
    D=json.loads((ROOT/'design.json').read_text());cases={a:tracks.load_case(rid,a) for a in D['arms']};arms=['S8','C8','base8','LS']
    for a,data in cases.items():
        f=ROOT/'cases'/f'{rid}-{a}'
        with np.load(f/'physical-target.npz') as z:
            c=(np.arange(72)+.5)/30;target=np.column_stack([np.interp(c,z['time_s'],v) for v in z['measured_xyz'].T])
            # The verified kinematic target translates with constant orientation.
            assert np.max(np.abs(z['q_xyzw']-z['q_xyzw'][0]))<1e-9
        data['pos']=data['pos']-target
    out=[]
    for i in tracks.WINDOWS:
        d=cases['S8'];ids=d['ids'][i];mask=(255*(ids==3)).astype('u1')
        mask[:9]=mask[-9:]=0;mask[:,:9]=mask[:,-9:]=0
        feat=cv2.goodFeaturesToTrack(d['gray']['sharp'][i],maxCorners=96,qualityLevel=.02,minDistance=6,mask=mask)
        xy=np.empty((0,2),'f4') if feat is None else feat[:,0]
        x,y=xy.round().astype(int).T;z=d['depth'][i,y,x]
        local=np.column_stack((np.ones(len(z)),(tracks.CENTER-xy)/tracks.F))*z[:,None]
        pts=d['pos'][i]+local@d['rot'][i].T
        tags=ids[y,x]
        assert (tags==3).all()
        for a in arms[1:]:
            v=tracks.score_window(pts,tags,{'S8':d,a:cases[a]},i)
            out.append(dict(first=i,arm=a,candidates=len(pts),common_visible=v['common_visible'],common_sharp=v['common_sharp'],arms=v['arms']))
    (ROOT/(rid+'-target-tracks.json')).write_text(json.dumps(out,allow_nan=False)+'\n')
if __name__=='__main__':process(sys.argv[1])
