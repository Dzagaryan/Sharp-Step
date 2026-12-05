from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter_ns
import numpy as np
from headroom import HERE,reference,score,write,digest
from spatial import model,photon

def compute(row,out):
    assert (HERE/'model.sha256').is_file()
    with np.load(HERE/'weights.npz') as z:coef=z['coef'];alpha=float(z['strength'])
    geom=reference(row,False);case,p,*_=geom
    with np.load(case/'vision/camera.npz') as z:raw=z['raw_rgb']
    images=[];times=[]
    for i,im in enumerate(raw):
        cost={};order=['Photon','spatial'] if (i+int(row[0][-2:]))%2 else ['spatial','Photon']
        for m in order:
            t=perf_counter_ns();v=photon(im)[0] if m=='Photon' else model(im,coef,alpha)
            cost[m]=(perf_counter_ns()-t)/1e6
            if m=='Photon':
                assert digest(v)==p['exposure_hashes'][i][0][2]
            else:
                images.append(v)
        if i in (0,24,96,101):
            bg,x,bins=model(im);pred=np.einsum('nck,nk->nc',x,coef[bins])
            truth=np.clip(np.rint(bg[4::8,4::8].reshape(-1,3)+alpha*pred),0,255).astype('u1')
            np.testing.assert_array_equal(truth,images[-1][4::8,4::8].reshape(-1,3))
        times.append(cost)
    d=score(row,'spatial',images,geom);d['time']=times;write(out/('-'.join(row)+'.json'),d)
if __name__=='__main__':
    a=ArgumentParser();a.add_argument('row',nargs=4);a.add_argument('--out',type=Path,required=True);v=a.parse_args();compute(v.row,v.out)
