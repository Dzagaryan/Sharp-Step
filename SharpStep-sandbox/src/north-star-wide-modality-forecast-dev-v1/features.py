"""Separate ingress for RGB, issued commands, and delayed telemetry; labels join only downstream."""
import csv,json,hashlib,sys
from collections import deque
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
W=HERE.parent/'north-star-moving-target-wide-dev-v1';A=HERE.parent/'north-star-moving-target-anticipation-dev-v1'
sys.path.insert(0,str(A));from policy import marker,F
def read(p):return json.loads(p.read_text())
def emit(path,a):
    with path.open('w') as f:json.dump(a,f,separators=(',',':'),allow_nan=False)
def rgb(path,acts):
    with np.load(path/'images.npz') as im:images=im['enhanced']
    frames=read(path/'branch.json')['frames'];history=deque(maxlen=3);rows={}
    for k,r in enumerate(acts):
        i=r['selected'];t=k/50
        if i is None:continue
        assert frames[i]['complete_s']<=t+1e-8
        assert hashlib.sha256(np.ascontiguousarray(images[i])).hexdigest()==frames[i]['enh_sha']
        seen=marker(images[i]);assert (None if seen is None else seen[0])==r['u']
        if seen is None:continue
        history.append((t,seen))
        if len(history)<3:continue
        t0,(x0,y0,_)=history[0];x,y,area=seen
        rows[k]=[(x-191.5)/F,(y-107.5)/F,np.log(area)/6,(x-x0)/(F*(t-t0)),(y-y0)/(F*(t-t0))]
    return rows

def commands(path,cutoffs):
    # This function cannot see the image, detections, inertial measurements or the label.
    with np.load(path/'actors.npz') as a:
        issue=a['time_s'];yaw=a['body_request'][:,2];targets=a['joint_target']
    assert len(issue)==len(targets)==120 and targets.shape[1]==12
    np.testing.assert_allclose(issue,np.arange(120)/50,rtol=0,atol=1e-8)
    bus=np.column_stack((yaw,targets)).astype(float);rows={}
    for key,t in cutoffs.items():
        last=int(np.searchsorted(issue,t-1e-8,side='left'))
        if last<5:continue
        source=issue[last-5:last];assert source[-1]<t-1e-8 and (last==len(issue) or issue[last]>=t-1e-8)
        rows[key]=dict(x=np.r_[bus[last-1],bus[last-5:last].mean(0)].tolist(),last=float(source[-1]),first=float(source[0]))
    return rows

def sensors(path,cutoffs):
    with np.load(path/'physics/trajectory.npz') as z:
        tt=z['time_s'];imu=z['imu'][0].astype(float);joint=z['joints'][0].astype(float);contact=z['contacts_n'][0].astype(float)
    rows={}
    for k,t in cutoffs.items():
        if t<.1-1e-9:continue
        def pos(stride,late):
            ts=tt[::stride]+late;idx=int(np.searchsorted(ts,t+1e-10,side='right'))-1
            assert idx>=0 and ts[idx]<=t+1e-10
            return idx*stride,float(ts[idx])
        gi,ig=pos(20,.020);ji,jg=pos(4,.020);fi,fg=pos(2,.005);q=joint[ji];q0=q[:12].reshape(3,4).mean(1);dq=q[12:].reshape(3,4).mean(1)
        rows[k]=dict(x=np.r_[imu[gi,:6],q0,dq,np.ravel(contact[fi])/100.].tolist(),latest=[ig,jg,fg])
    return rows

def geometry_label(split,route):
    if split=='TRAIN':return [x['used_correct'] for x in read(W/'scores'/(route+'-wide_closed.json'))['rows']]
    with (A/'frames.csv').open() as f:rows=[r for r in csv.DictReader(f) if r['route']==route and r['arm']=='base']
    assert [int(r['frame']) for r in rows]==list(range(72))
    return [r['used_correct']=='True' for r in rows]

def examples(split,route):
    base=W if split=='TRAIN' else A;folder=base/'cases'/(route+'-base');applied=read(folder/'branch.json')['applied']
    ts={k:k/50 for k in range(len(applied))}
    R=rgb(folder,applied);J=commands(folder,ts);S=sensors(folder,ts)
    blind=commands(folder,{i:(i+.5)/30 for i in range(51)})
    target=geometry_label(split,route);assert len(target)==72
    selected={q['selected']:k for k,q in enumerate(applied) if q['selected'] is not None};assert len(selected)==sum(q['selected'] is not None for q in applied)
    out=[]
    for i in range(51):
        y=int(not all(target[i+6:i+10]));k=selected.get(i);x={};src={}
        if k is not None:
            if k in R:x['R']=R[k]
            if k in J:
                x['J']=J[k]['x'];src['issued_prior']=J[k]['last']
                assert applied[int(round(J[k]['last']*50))]['issued_host']<applied[k]['applied_host']
            if k in R and k in J:x['RJ']=R[k]+J[k]['x']
            if k in R and k in S:
                x['RS']=R[k]+S[k]['x'];src['sensor_available']=S[k]['latest']
                if k in J:x['RSJ']=x['RS']+J[k]['x']
        if i in blind:x['J_center']=blind[i]['x'];src['center_prior']=blind[i]['last']
        out.append(dict(route=route,i=i,tick=k,scheduled=(i+.5)/30,y=y,x=x,src=src))
    return out
