"""Run each named point independently on the actual RGB, then join to a held-out grading function."""
import argparse,ast,hashlib,json,sys,time
from pathlib import Path
import cv2,numpy as np
from inputs import HERE,inputs,rd,P,B,fp
from endpoint import summarize
TOP=HERE.parent;sys.path.insert(0,str(TOP))
from tracker import PointTracker
STREAM={'F8':'photon8','S':'S','P':'P'}
def run(gray,query,affine):
    model=PointTracker(gray[0],query,affine)
    frames=[model.advance(p) for p in gray[1:]]
    return tuple(np.stack(part) for part in zip(*frames))
def static_contract():
    root=ast.parse((TOP/'tracker.py').read_text())
    imports=[n.names[0].name for n in root.body if isinstance(n,ast.Import)]
    assert imports==['cv2','numpy']
    forbidden={'open','load','imread','np.load','compile','eval','getattr','__import__'}
    assert not {n.id for n in ast.walk(root) if isinstance(n,ast.Name)}&forbidden
    func=next(x for x in root.body if isinstance(x,ast.ClassDef) and x.name=='PointTracker')
    args={x.name:[a.arg for a in x.args.args] for x in func.body if isinstance(x,ast.FunctionDef)}
    assert args=={'__init__':['self','image','queries','affine'],'advance':['self','image']}
    return {'imports':imports,'entry_points':args,'operator_sha':hashlib.sha256((TOP/'tracker.py').read_bytes()).hexdigest()}
def main():
    cv2.setNumThreads(1);counts=dict(paths=0,source_rgb_frames=0,full_endpoint_values=0,isolated_trace_positions=0,altered_batch_positions=0,prefix_steps=0,states_with_host_ACK=0)
    case={};tstore={}
    for spec in rd(P/'design.json')['clips']:
        clip=spec['clip_id'];truth,tags,signals,_,sched=inputs(clip);q0=truth[0].copy();masks={'all':np.ones(len(tags),bool),'panel':tags==7}
        off=rd(TOP/'scores'/(clip+'.json'));case[clip]={};assert len(off['targets'])==len(tags)
        np.testing.assert_array_equal(q0,np.array([p['xy0'] for p in off['targets']],dtype='f4'))
        for arm,key in STREAM.items():
            rep=off['cases'][key];gray=tuple(cv2.cvtColor(x,cv2.COLOR_RGB2GRAY) for x in signals[arm])
            assert tuple(rep['schedule'])==sched[arm] and rep['RGB_sha']==[fp(x) for x in signals[arm]];counts['source_rgb_frames']+=len(gray)
            for aff,name in ((False,'original_LK'),(True,'local_affine')):
                xy,ok,la=run(gray,q0.copy(),aff);signed=rep['methods'][name]
                np.testing.assert_array_equal(xy,np.array(signed['track_xy'],dtype='f4'))
                np.testing.assert_array_equal(la,np.array(signed['labels']))
                counts['full_endpoint_values']+=len(q0)
                for sub,ms in masks.items():
                    val=summarize(xy,ok,truth,ms);a=signed['metrics'][sub]
                    assert val['epe']==a['epe'] and val['retained']==a['retained'] and val['n']==a['n']
                    assert int((~ok[-1,ms]).sum())==a['lost']
                if aff:
                    # Every target is replayed alone, so the set of future-selected benchmark points
                    # cannot act as context for a model that fits one collective transform.
                    for j,point in enumerate(q0):
                        x,v,l=run(gray,point[None],True)
                        np.testing.assert_array_equal(x[:,0],xy[:,j]);np.testing.assert_array_equal(v[:,0],ok[:,j]);np.testing.assert_array_equal(l[:,0],la[:,j])
                        counts['isolated_trace_positions']+=len(x)
                    order=np.roll(np.arange(len(q0))[::-1],2)
                    query=np.vstack((q0[order],q0[[0]],np.array([[31.,23.],[355.,196.]],dtype='f4')));x,v,l=run(gray,query,True)
                    np.testing.assert_array_equal(x[:,:len(order)],xy[:,order]);np.testing.assert_array_equal(v[:,:len(order)],ok[:,order]);np.testing.assert_array_equal(l[:,:len(order)],la[:,order])
                    counts['altered_batch_positions']+=len(q0)*len(x)
                    # A genuinely shortened file and deterministic noise after a cutoff both
                    # preserve the entire already emitted trajectory. Use two distinct cutoffs.
                    for nb in [3,9]:
                        xs,vs,ls=run(gray[:nb],q0,True);np.testing.assert_array_equal(xs,xy[:nb-1]);np.testing.assert_array_equal(vs,ok[:nb-1]);np.testing.assert_array_equal(ls,la[:nb-1])
                        rng=np.random.default_rng(441+nb);x,v,l=run(gray[:nb]+tuple(rng.integers(0,256,gray[0].shape,'u1') for _ in gray[nb:]),q0,True)
                        np.testing.assert_array_equal(x[:nb-1],xs);np.testing.assert_array_equal(v[:nb-1],vs);np.testing.assert_array_equal(l[:nb-1],ls);counts['prefix_steps']+=nb-1
                case[clip][arm+'_'+name]=dict(all=signed['metrics']['all'],panel=signed['metrics']['panel'],rgb=fp(np.stack(signals[arm])))
                counts['paths']+=1
    return dict(checks=counts,static=static_contract(),cases=case)
if __name__=='__main__':
    (HERE/'results.json').write_text(json.dumps(main(),sort_keys=True,indent=1)+'\n')
