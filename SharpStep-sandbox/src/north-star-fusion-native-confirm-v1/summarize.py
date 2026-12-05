"""Первичная статистика actual: независимые старты, одна задача и три собственных пути."""
import importlib.util,itertools,json
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import binomtest
H=Path(__file__).resolve().parent;P=H.parent/'north-star-affine-ready-notify-dev-v1'
s=importlib.util.spec_from_file_location('old_aggregation',P/'summarize.py');old=importlib.util.module_from_spec(s);s.loader.exec_module(old)
def read(p):return json.loads(p.read_text())
D=read(H/'design.json')
def paired(x):
    x=np.array(x,float)
    if not len(x):return dict(n=0,mean=None)
    rng=np.random.default_rng(D['bootstrap_seed']);lo,hi=np.quantile(x[rng.integers(0,len(x),(20000,len(x)))].mean(1),[.025,.975]);z=x[x!=0]
    return dict(n=len(x),mean=float(x.mean()),ci=[float(lo),float(hi)],signed_p=float(binomtest(int(sum(z>0)),len(z)).pvalue) if len(z) else 1.,wins=int(sum(x>0)),ties=int(sum(x==0)),values=x.tolist())
def stability(path):
    with np.load(path/'physics/trajectory.npz') as v:
        R=Rotation.from_quat(v['camera_orientation_wxyz'][0][:,[1,2,3,0]]).as_matrix();h=(v['camera_position_m'][0]-np.einsum('tij,j->ti',R,D['camera_offset_m']))[:,2];tilt=np.degrees(np.arccos(np.clip(R[:,2,2],-1,1)))
        ids=np.flatnonzero((h<.18)|(tilt>50));return dict(min_height_m=float(h.min()),max_tilt_deg=float(tilt.max()),first_s=None if not len(ids) else float(v['time_s'][ids[0]]))
def main(folder):
    cases={};allrows={};pairs={};names=[c['route'] for c in D['clips'] if not c['repeat']]
    for name,arm in D['assignments']:
        key=name+'-'+arm;o=read(H/folder/(key+'.json'));r=o['rows'];allrows[key]=r
        cases[key]=dict(anchor=o['anchor'],qualified_material=o['initial_qualified'],actual_material_ray=o['physical_ray'],health=o['clock'],retired=o['retired'],motors=o['actual_actions'],primary=old.pool(r[:60]),tail=old.pool(r[60:]),all72=old.pool(r),stability=stability(H/'cases'/key))
    for c in D['clips']:
        rid=c['clip_id'];pairs[rid]={}
        for a,b in itertools.combinations(D['arms'],2):
            with patch.object(old,'H',H):m=old.motions(rid,a,b,cases)
            pa=H/'cases'/(rid+'-'+a);pb=H/'cases'/(rid+'-'+b);tick=m['motors']['raw_actor']['first']
            with np.load(pa/'vision/frames.npz') as l,np.load(pb/'vision/frames.npz') as r:
                k=72 if tick is None else int(np.searchsorted(l['subframe_s'][:,-1],tick/50+1e-10,side='right'))
                for field in ('raw','enhanced'):np.testing.assert_array_equal(l[field][:k],r[field][:k])
            x,y=cases[rid+'-'+a],cases[rid+'-'+b]
            m['image_assignment_identical']=bool(x['anchor'] and y['anchor'] and np.linalg.norm(np.array(x['anchor']['query'])-y['anchor']['query'])<1e-9 and x['anchor']['material']==y['anchor']['material'])
            m['n_verified_equal_prefix']=k;pairs[rid][a+'_vs_'+b]=m
    primary={a:old.pool([r for n in names for r in allrows[n+'-'+a][:60]]) for a in D['arms']}
    inference={}
    for a in D['arms'][:2]:
        i={}
        for field,sign in [('act_penalty',1),('center_penalty',1),('act_aim_deg',1),('correct_and_in_33ms',-1),('p95_common_ms',1)]:
            d=[]
            for n in names:
                x=cases[n+'-'+a]['primary'][field];y=cases[n+'-ready-fusion']['primary'][field]
                if x is not None and y is not None:d.append(sign*(x-y))
            i[field]=paired(d)
        inference[a]=i
    f=[cases[n+'-ready-fusion']['primary'] for n in names]
    gate=dict(health=all(c['health']['qualified'] for c in cases.values()),operational_95_all=all(r['correct_and_in_33ms']>=57 for r in f),p95_all=all(r['p95_common_ms'] is not None and r['p95_common_ms']<=1000/30 for r in f),n_reliable=sum(r['correct_and_in_33ms']>=57 for r in f),n_independent=len(names))
    repeat={}
    for a in D['arms']:
        first=H/'cases'/(names[0]+'-'+a);again=H/'cases'/(names[0]+'-repeat-'+a)
        with np.load(first/'actors.npz') as x,np.load(again/'actors.npz') as y:
            m=np.any(x['raw_actor']!=y['raw_actor'],axis=1).sum()
        with np.load(first/'vision/frames.npz') as x,np.load(again/'vision/frames.npz') as y:
            images=np.any(x['enhanced']!=y['enhanced'],axis=(1,2,3)).sum()
        repeat[a]=dict(different_motors=int(m),different_rgbs=int(images))
    return dict(primary=primary,operational_gate=gate,paired_inference=inference,pairs=pairs,cases=cases,repeat=repeat)
if __name__=='__main__':
    v=main(sys.argv[1]);dst=H/'results.json'
    if '--check' in sys.argv:assert v==read(dst)
    else:dst.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
