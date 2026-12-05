from pathlib import Path
import json,sys,numpy as np
HERE=Path(__file__).resolve().parent;BASE=HERE.parent
sys.path.insert(0,str(BASE/'physical-streaming-pose'))
from schedule_live import nearest,ride_info,write,OLDRES
from modules import data,geo,module
S=module('prior_stereo_schedule',BASE/'physical-stereo-correspondence/source.py')
def main():
    d,*_=ride_info('holdout');t=d['left_t']
    ex,audit=S.ranges('long',d,True)
    st=json.loads((BASE/'physical-stereo-correspondence/design.json').read_text())['long']['windows']
    for r in st:ex[max(r['left'][0]-2,0):r['left'][-1]+3]=True
    edges=np.linspace(0,len(t),9);rows=[]
    for b,(a,z) in enumerate(zip(edges,edges[1:])):
        bounds=np.linspace((a+z)/2,z,4)
        for k,(lo,hi) in enumerate(zip(bounds,bounds[1:])):
            for j in sorted(range(int(bounds[0]),int(bounds[-1])-123),key=lambda j:abs(j-(lo+hi)/2)):
                ids=nearest(t,t[j]+np.arange(37)/30);rr=nearest(d['right_t'],t[ids[[0,12,24]]])
                if ex[j-11:ids[-1]+2].any() or max(abs(t[ids[[0,12,24]]]-d['right_t'][rr]))>.002:continue
                assert np.max(abs(t[ids]-(t[j]+np.arange(37)/30)))<.0055
                rows.append(dict(b=b,i=k,j=j,ids=ids.tolist(),right=rr.tolist()))
                ex[j-11:ids[-1]+2]=True;break
    assert len(rows)==24
    # Only previously known data for development. Four differing raw-failure outcomes and two regular slots.
    old=json.loads((BASE/'physical-streaming-pose/design.json').read_text())['new']
    dev=[next(r for r in old if r['b']==b and r['i']==i) for b,i in [(0,0),(0,2),(2,1),(3,0),(5,2),(7,5)]]
    write(HERE/'design.json',dict(new=rows,dev=dev,previous=audit,extra_stereo=len(st)))
if __name__=='__main__':main()
