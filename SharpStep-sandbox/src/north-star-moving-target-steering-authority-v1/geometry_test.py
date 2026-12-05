"""Строгие азимутальные исключения и пиксельные свидетели на измеренных позах."""
from collections import Counter
import csv
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation,Slerp

ROOT=Path(__file__).resolve().parent
WIDE=ROOT.parent/'north-star-moving-target-wide-dev-v1'
SRC=ROOT.parent/'north-star-moving-target-deadline-dev-v1'
sys.path.insert(0,str(SRC))
from world import make_view, geometry
D=json.loads((WIDE/'design.json').read_text())
FX=D['wide_fx_px']
CW,CH=192/FX,108/FX
CORNERS=np.array(list(product((-1,1),repeat=3)))*np.array(D['size'])/2
NORMALS=np.array([[1.,0,0],[CW,-1,0],[CW,1,0],[CH,0,-1],[CH,0,1]])
SIDES=['back','left','right','above','below']
INTERVALS=[.02,.1,.3]
RATES=[1.4*s for s in INTERVALS]
read=lambda p:json.loads(p.read_text())


def wr(name,rows):
    with (ROOT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)


def slope_extrema(a,b,c,l,r,d,u):
    """Экстремумы (a+b*y+c*z)/sqrt(1+y²+z²) на полном прямоугольнике."""
    pts=[(y,z) for y,z in product((l,r),(d,u))]
    for y in (l,r):
        den=a+b*y
        if abs(den)>1e-14:
            z=c*(1+y*y)/den
            if d<z<u:pts.append((y,z))
    for z in (d,u):
        den=a+c*z
        if abs(den)>1e-14:
            y=b*(1+z*z)/den
            if l<y<r:pts.append((y,z))
    if abs(a)>1e-14 and l<=b/a<=r and d<=c/a<=u:pts.append((b/a,c/a))
    values=[(a+b*y+c*z)/np.sqrt(1+y*y+z*z) for y,z in pts]
    return min(values),max(values)


def axis_range_on_box(deltas,axis):
    low,high=deltas.min(axis=0),deltas.max(axis=0)
    if np.all(low<=0) and np.all(high>=0):return -1.,1.
    partial=[]
    for k in range(3):
        t=[i for i in range(3) if i!=k]
        for v in [low[k],high[k]]:
            if abs(v)<1.e-12:return -1.,1.
            q=abs(v)
            partial.append(slope_extrema(np.sign(v)*axis[k],*axis[t],low[t[0]]/q,high[t[0]]/q,low[t[1]]/q,high[t[1]]/q))
    return min(z[0] for z in partial),max(z[1] for z in partial)


def analytical(deltas,rot,axis):
    """Азимутальное вращение не меняет проекцию единичного луча на свою ось."""
    h=rot.T@axis
    fr=slope_extrema(*h,-CW,CW,-CH,CH)
    tar=axis_range_on_box(deltas,axis)
    tilt_gap=max(0.,np.arcsin(np.clip(tar[0],-1,1))-np.arcsin(np.clip(fr[1],-1,1)),
                      np.arcsin(np.clip(fr[0],-1,1))-np.arcsin(np.clip(tar[1],-1,1)))
    # Максимум по всем углам ограниченного поворота проверяется аналитически.
    n=NORMALS@rot.T
    C=np.outer(deltas@axis,n@axis)
    A=deltas@n.T-C
    B=deltas@np.cross(axis,n).T
    arg=np.arctan2(B,A)
    exclusions=[]
    for bound in RATES:
        m=np.maximum(A*np.cos(bound)+B*np.sin(bound),A*np.cos(bound)-B*np.sin(bound))
        m=np.where(abs(arg)<=bound,np.hypot(A,B),m)+C
        exclusions.append(bool(np.any(np.max(m,axis=0)<-1e-9) or tilt_gap>1.e-8))
    return float(np.degrees(tilt_gap)),exclusions


def run(s):
    rid=s['clip_id'];path=WIDE/'cases'/(rid+'-base')
    rows=read(WIDE/'scores'/(rid+'-wide_closed.json'))['rows'][:60]
    with np.load(path/'physics/trajectory.npz') as b,np.load(path/'physical-target.npz') as obj,np.load(path/'actors.npz') as acts:
        t=b['time_s'];cam=b['camera_position_m'][0];quat=b['camera_orientation_wxyz'][0][:,[1,2,3,0]]
        target=obj['measured_xyz'];cmd=acts['body_request'];at=acts['time_s']
    assert np.allclose(cmd[:,0],.12) and np.all(cmd[:,1]==0) and np.max(abs(cmd[:,2]))<=.700001
    assert s['command_waypoints']==[[-2.,0,0,0],[-1.6,0,0,0],[-.4,.12,0,0],[2.4,.12,0,0]]
    slerp=Slerp(t,Rotation.from_quat(quat))
    interp=lambda tt,arr:np.stack([np.interp(tt,t,v) for v in arr.T],axis=-1)
    view=make_view(D,s['scene_seed']);view.lens[:2]=FX
    logs=[];centers=[]
    for row in rows:
        f=row['frame'];c=(f+.5)/30;ms=row['exposure_ms'];tc=[c]
        pp=interp(tc,cam)[0];rr=slerp(tc).as_matrix()[0];point=interp(tc,target)[0]
        delta=(point+CORNERS)-pp
        side=[n for n,v in zip(SIDES,np.max(delta@(NORMALS@rr.T).T,axis=0),strict=True) if v< -1e-9]
        item=dict(route=rid,frame=f,used=row['used_correct'],area=row['area'],cause=row['cause'],sides='/'.join(side),yaw_command_at_open=float(cmd[np.searchsorted(at,c-ms/2000,side='right')-1,2]))
        if row['used_correct']:
            centers.append(item);continue
        ts=c+((np.arange(24)+.5)/24-.5)*(ms/1000)
        for k,(p,q,x) in enumerate(zip(interp(ts,cam),slerp(ts).as_matrix(),interp(ts,target),strict=True)):
            corners=x+CORNERS-p;planes=np.max(corners@(NORMALS@q.T).T,axis=0)
            rec=dict(route=rid,frame=f,sub=k,time_s=ts[k],sides='/'.join(n for n,v in zip(SIDES,planes,strict=True) if v< -1e-9))
            for name,axis in [('world',np.array([0.,0.,1.])),('body',q[:,2])]:
                gap,ex=analytical(corners,q,axis)
                rec[name+'_vertical_gap_deg']=gap
                for h,v in zip((20,100,300),ex,strict=True):rec[f'{name}_impossible_{h}']=v
            logs.append(rec)
        geometry(D,view,point)
        # Не подбираем контроллер. Угловая решётка ищет лишь конструктивный свидетель луча.
        angles=np.arange(-24.,24.0001,.5)
        for name,axis in [('world',np.array([0.,0.,1.])),('body',rr[:,2])]:
            count={}
            for angle in angles:
                rq=Rotation.from_rotvec(np.radians(angle)*axis).as_matrix()@rr
                if np.any(np.max(delta@(NORMALS@rq.T).T,axis=0)<-1e-9):count[angle]=0;continue
                view.paint(pp,rq);count[angle]=int(np.count_nonzero(view.ids==3))
            assert count[0.]==row['area']
            for threshold in (25,80):
                ok=[angle for angle,area in count.items() if area>=threshold]
                item[name+f'_witness_{threshold}_deg']=None if not ok else min(ok,key=abs)
            item[name+'_max_center_area']=max(count.values())
        centers.append(item)
    return centers,logs


if __name__=='__main__':
    centers=[];logs=[]
    for s in D['clips']:
        cs,ls=run(s);centers+=cs;logs+=ls
    fields={k:None for row in centers for k in row}
    wr('centers.csv',[dict(fields,**v) for v in centers]);wr('subposes.csv',logs)
    probes=[]
    for z in centers:
        if z['used']:continue
        g=[r for r in logs if r['route']==z['route'] and r['frame']==z['frame']]
        assert len(g)==24
        m=dict(z,exposure_sides=dict(Counter(s['sides'] for s in g)))
        for a in ('world','body'):
            m[a+'_min_elevation_gap_deg']=min(s[a+'_vertical_gap_deg'] for s in g)
            for h in (20,100,300):m[f'{a}_all_impossible_{h}']=all(s[f'{a}_impossible_{h}'] for s in g)
        probes.append(m)
    (ROOT/'geometry.json').write_text(json.dumps(probes,indent=2,default=np.generic.item)+'\n')
