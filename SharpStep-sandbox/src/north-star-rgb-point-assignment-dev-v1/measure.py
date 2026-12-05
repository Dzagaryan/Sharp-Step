"""Replay every admissible first-frame alternative on equal archived motion and photons."""
import json,os,sys
from pathlib import Path
from time import perf_counter_ns
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np
from selector import analyze,angles

H=Path(__file__).resolve().parent
RUNS=H.parent
sys.path.insert(0,str(RUNS/'north-star-affine-native-point-dev-v1'))
from ray import Ray
from point import Consumer

A=['anticipate-01','anticipate-04','fixed-point-new-01','fixed-point-new-02']
B=[f'prospective-{i:02d}' for i in range(1,7)]
ARMS=['ready-affine','ready-lk']
MODES=['B','N','Q','U','T']

def rd(p):return json.loads(p.read_text())
def wr(p,a):p.write_text(json.dumps(a,sort_keys=True,indent=1,allow_nan=False)+'\n')

def visible(p,q,geo,xyz,kinds):
    # Exact visibility with moving cuboid at this true scene time and independently
    # check the registered nearest raster position, ID and optical-Z tolerance.
    norms=xyz-p;local=norms@q
    with np.errstate(divide='ignore',invalid='ignore'):
        uv=np.array([geo.cx,geo.cy])-geo.f*local[:,1:]/local[:,:1]
    keep=(local[:,0]>0)&(uv[:,0]>=0)&(uv[:,0]<=383)&(uv[:,1]>=0)&(uv[:,1]<=215)
    idx=np.rint(np.nan_to_num(uv)).astype(int)
    u=idx[:,0].clip(0,383);v=idx[:,1].clip(0,215)
    keep &= (geo.view.ids[v,u]==kinds)&(abs(geo.view.depth[v,u]-local[:,0])<=np.maximum(.02,.02*local[:,0]))
    safe=np.where(abs(norms)>1e-14,norms,1e-14)
    bounds=geo.view.bounds
    far=np.maximum((bounds[:3]-p)/safe,(bounds[3:]-p)/safe)
    axis=far.argmin(1);best=np.min(far,axis=1);hit=np.where((axis==2)&(norms[:,2]<0),1,np.where((axis==0)&(norms[:,0]>0),2,6))
    for j,box in enumerate(geo.view.boxes):
        aa=(box[:3]-p)/safe;bb=(box[3:]-p)/safe
        near=np.minimum(aa,bb).max(1);end=np.maximum(aa,bb).min(1)
        closer=(near>0)&(near<=end)&(near<best)
        best=np.where(closer,near,best);hit=np.where(closer,3+j,hit)
    return uv,keep&(hit==kinds)&(abs(best-1)<=.0001)

def benchmark_route(arg):
    phase,route,arm,cpu=arg;os.sched_setaffinity(0,{cpu});cv2.setNumThreads(1)
    output=H/'scores'/phase;output.mkdir(parents=True,exist_ok=True)
    pack=RUNS/('north-star-affine-ready-notify-dev-v1' if phase=='A' else 'north-star-ready-point-prospective-v1')
    case=pack/'cases'/(route+'-'+arm);cfg=rd(pack/'design.json');spec=next(v for v in cfg['clips'] if v['clip_id']==route)
    with np.load(case/'vision/frames.npz') as z:rgb=z['enhanced'][:60];center=z['centers_s'][:60]
    gray=[cv2.cvtColor(im,cv2.COLOR_RGB2GRAY) for im in rgb]
    with np.load(case/'vision/motor-rgb.npz') as z:
        ids=z['frame_id'];motor=z['rgb']
        for i,j in enumerate(ids):
            if j<60:assert motor[i].tobytes()==rgb[j].tobytes()
    events=rd(case/'events.json');byframe={a['selected']:a for a in events['acts'] if a['selected'] is not None}
    pool,choice=analyze(rgb[0],gray[0])
    assert len(pool)>0 and events['frames'][0]['worker']['point']['xy']==pool[choice['B']].tolist()
    geo=Ray(cfg,spec,case)
    anchors=[geo.anchor(center[0],xy) for xy in pool];xyz=np.array([a.get('exact_xyz',a['xyz']) for a in anchors])
    qualified=np.array([a['qualified'] and a.get('exact_valid',False) for a in anchors])
    kinds=np.array([a['material'] for a in anchors])
    true={k:np.zeros((60,len(pool),2)) for k in ('center','act')};valid={k:np.zeros((60,len(pool)),bool) for k in true}
    for i,c in enumerate(center):
        for tag,t in [('center',c),('act',byframe[i]['sim'] if i in byframe else None)]:
            if t is None:continue
            p,q=geo.paint(t);tr,vi=visible(p,q,geo,xyz,kinds)
            true[tag][i]=tr;valid[tag][i]=vi&qualified
    old=rd(pack/'scores'/(route+'-'+arm+'.json'))
    recorder=old['rows'][:60]
    oldid=choice['B']
    assert bool(qualified[oldid])==bool(old['anchor']['qualified'] and old['anchor']['exact_valid'])
    observed=[];expected=[]
    for i,z in enumerate(recorder):
        if z['act_truth'] is not None and valid['act'][i,oldid]:
            assert np.linalg.norm(true['act'][i,oldid]-z['act_truth'])<.0001
        if qualified[oldid]:
            observed.append(bool(valid['act'][i,oldid]));expected.append(z['act_truth'] is not None)
    accepted=[]
    for j,xy in enumerate(pool):
        con=Consumer(True);con.previous=0;con.last=xy.copy();con.initial_frame=0
        con.template=cv2.getRectSubPix(gray[0],(23,23),tuple(xy))
        from tracker import PointTracker
        con.backend=PointTracker(gray[0],[xy],True)
        history=[dict(xy=xy.tolist(),mode='assigned')]
        history += [con.eat(i,rgb[i]) for i in range(1,60)]
        data=np.array([h['xy'] if h['xy'] is not None else [np.nan,np.nan] for h in history])
        if j==oldid and arm=='ready-affine':
            for i,h in enumerate(history):
                expected_xy=events['frames'][i]['worker']['point']['xy']
                if h['xy'] is None:assert expected_xy is None
                else:np.testing.assert_array_equal(h['xy'],expected_xy)
        entry=dict(xy=xy.tolist(),angles_deg=angles(xy).tolist(),material=int(kinds[j]),qualified=bool(qualified[j]),
                   initial_depth=float(anchors[j]['z']),received_xy=int(np.isfinite(data[:,0]).sum()),recovers=sum(h['mode']=='recovered' for h in history))
        for tag in true:
            ok=np.isfinite(data[:,0])&valid[tag][:,j]
            dist=np.linalg.norm(data-true[tag][:,j],axis=1);good=ok&(dist<=1.5)
            cost=np.where(ok,np.minimum(8.,dist),8.)
            entry[tag]=dict(correct=int(good.sum()),penalty=float(cost.mean()),visible=int(valid[tag][:,j].sum()),
                            available=int(ok.sum()),prefix=int(np.cumprod(good).sum()))
        accepted.append(entry)
    result=dict(phase=phase,route=route,arm=arm,choice=choice,candidates=accepted,matched_archived_baseline_rgb=True,
                baseline_visibility_agrees=int(sum(a==b for a,b in zip(observed,expected))),baseline_visibility_compared=len(observed))
    wr(output/(route+'-'+arm+'.json'),result)

def run(phase):
    if phase=='B':assert (H/'selection.sha256').exists()
    rs=A if phase=='A' else B
    lanes=[23,25,27,29]
    jobs=[(phase,r,a) for r in rs for a in ARMS]
    with ProcessPoolExecutor(len(lanes)) as ex:
        futs=[ex.submit(lane,[(ph,r,a,cpu) for ph,r,a in jobs[i::len(lanes)]]) for i,cpu in enumerate(lanes)]
        for f in futs:f.result()
def lane(jobs):
    for job in jobs:benchmark_route(job)
if __name__=='__main__':run(sys.argv[1])
