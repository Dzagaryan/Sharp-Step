from itertools import permutations
from concurrent.futures import ProcessPoolExecutor
import argparse,os,itertools
from shared import (H,D,BRANCH,read,write,archive,ports,get_receipt,WEIGHTS,forecast,relative,subposes,compare_geometry,sha)
import sys
sys.path.insert(0,str(H))
from aggregate import desc
import numpy as np
def family(job):
    info,cpu=job;os.sched_setaffinity(0,{cpu})
    f=info['family'];zs=[];ports_=[];pk=[];rows=[];tree=read(H/'physics.json')['families'][f]
    if not tree['qualified']:return f,None
    for b in BRANCH:
        src=H/'physical'/(f+'-'+b)
        zs.append(archive(src/'shutter-poses.npz'));ports_.append(ports(src)[0]);pk.append(get_receipt(src));rows.append(read(H/'scores'/(f+'-'+b+'.json'))['rows'])
    out={}
    for ms in [20,8]:
        out[str(ms)]={}
        frames=[]
        for ix,ff in enumerate(tree['early']):
            inputs=[z['center_s'][ff] for z in zs];assert len(set(inputs))==1
            c=inputs[0];l=rows[0][ix]['lock']
            preds=[subposes(forecast(s,c,l,WEIGHTS,p),z[f'times_ms{ms}'][ff]-c) for s,p,z in zip(ports_,pk,zs)]
            assert all(sha(x)==r[ix]['exposures'][str(ms)]['geometry']['HP']['trajectory_sha'] for x,r in zip(preds,rows))
            g=[relative(z,ms,ff) for z in zs]
            mat=np.array([[compare_geometry(p,ground)['w2_mse'] for ground in g] for p in preds])
            np.testing.assert_allclose(mat.diagonal(),[r[ix]['exposures'][str(ms)]['geometry']['HP']['canonical']['w2_mse'] for r in rows],atol=1e-12)
            frames.append(mat)
        for label,mats in [('both',frames),('first',frames[:1]),('second',frames[-1:])]:
            matrix=np.mean(mats,axis=0)
            perm={''.join(map(str,a)):float(np.sqrt(np.mean(matrix[a,np.arange(3)]))) for a in itertools.permutations(range(3))}
            truth=perm['012'];wrong=[v for k,v in perm.items() if all(int(c)!=i for i,c in enumerate(k))]
            rnd=float(np.sqrt(matrix.mean()));der=float(np.sqrt(np.mean(np.square(wrong))))
            out[str(ms)][label]=dict(correct=truth,random=rnd,gain=rnd-truth,derangement=der,derangement_gain=der-truth,permutations=perm,rank=1+sum(x<truth-1e-12 for x in perm.values()),matrix_mse=matrix.tolist())
    return f,out
def main(output):
    cpus=(12,14,16)
    with ProcessPoolExecutor(3) as ex:rows=dict(ex.map(family,[(f,cpus[i%3]) for i,f in enumerate(D['families'])]))
    sts={ms:{period:{k:desc([r[ms][period][k] for r in rows.values() if r]) for k in ('correct','random','gain','derangement','derangement_gain')} for period in ('both','first','second')} for ms in ('20','8')}
    write(output,dict(families=rows,summary=sts))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=lambda x:H/x);a=p.parse_args();main(a.output)
