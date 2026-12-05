"""Exact continuous segment vs visual cuboid, clearance and maximum inward depth."""
from collections import Counter
import json
import os
from pathlib import Path
os.sched_setaffinity(0,{24})
for var in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[var]="1"
import numpy as np

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent/"north-star-sustained-discovery-v1"


def read(p):
    return json.loads(p.read_text())


def bounds(a,d,lo,hi):
    inside=np.ones(len(a),bool);start=np.zeros(len(a));end=np.ones(len(a))
    for k in range(3):
        inactive=d[:,k]==0
        inside&=~inactive|((a[:,k]>=lo[k])&(a[:,k]<=hi[k]))
        v=np.where(inactive,1.,d[:,k]);l=(lo[k]-a[:,k])/v;r=(hi[k]-a[:,k])/v
        start=np.maximum(start,np.where(inactive,-np.inf,np.minimum(l,r)))
        end=np.minimum(end,np.where(inactive,np.inf,np.maximum(l,r)))
    return np.flatnonzero(inside&(start<=end)),start,end


def depth(a,d,lo,hi,low,high):
    """An inward depth is the minimum of the six affine signed face distances."""
    b=np.hstack((a-lo,hi-a));s=np.hstack((d,-d))
    best=np.minimum.reduce(b+s*low[:,None],axis=1);best_t=low.copy()
    def update(t):
        val=np.min(b+s*t[:,None],axis=1)
        win=val>best
        best[win]=val[win];best_t[win]=t[win]
    update(high)
    for j in range(6):
        for k in range(j):
            denom=s[:,k]-s[:,j]
            t=np.divide(b[:,j]-b[:,k],denom,out=low.copy(),where=denom!=0)
            update(np.clip(t,low,high))
    return best,best_t


def nearest(a,d,lo,hi):
    """Exact Euclidean minimum over each trace segment via its seven quadratic intervals."""
    impacts=[np.zeros(len(a)),np.ones(len(a))]
    for ax in range(3):
        for edge in (lo[ax],hi[ax]):
            impacts.append(np.clip(np.divide(edge-a[:,ax],d[:,ax],out=np.zeros(len(a)),where=d[:,ax]!=0),0.,1.))
    knots=np.sort(impacts,axis=0)
    best=np.full(len(a),np.inf);best_t=np.zeros(len(a))
    for l,r in zip(knots[:-1],knots[1:]):
        mid=a+d*((l+r)/2)[:,None]
        active=(mid<lo)|(mid>hi)
        edge=np.clip(mid,lo,hi)
        dd=d*active
        u=np.divide(np.sum(dd*(edge-a),axis=1),np.sum(dd*dd,axis=1),
                    out=l.copy(),where=np.any(dd!=0,axis=1))
        u=np.clip(u,l,r)
        x=a+d*u[:,None]
        v=np.linalg.norm(x-np.clip(x,lo,hi),axis=1)
        better=v<best
        best[better]=v[better];best_t[better]=u[better]
    return best,best_t


def spans(t,idx,low,high):
    times=[]
    for j in idx:
        a=t[j]+(t[j+1]-t[j])*low[j]
        b=t[j]+(t[j+1]-t[j])*high[j]
        if times and abs(times[-1][1]-a)<=1e-10:
            times[-1][1]=float(b)
        else:
            times.append([float(a),float(b)])
    return times


def analyze_object(x,t,lo,hi):
    a=x[:-1];d=np.diff(x,axis=0)
    h,u,v=bounds(a,d,lo,hi)
    hm,um,vm=bounds(a,d,lo-.01,hi+.01)
    span=spans(t,h,u,v);margin=spans(t,hm,um,vm)
    inward=0.;deep_time=None
    if len(h):
        vals,ti=depth(a[h],d[h],lo,hi,u[h],v[h])
        z=np.argmax(vals);ind=h[z]
        inward=max(0.,float(vals[z]))
        deep_time=float(t[ind]+(t[ind+1]-t[ind])*ti[z])
    dist,when=nearest(a,d,lo,hi);ix=np.argmin(dist)
    if inward>1e-9:
        cls="penetration"
    elif len(h):
        cls="boundary_contact_only"
    else:
        cls="margin_only" if len(hm) else "clear"
    return dict(classification=cls,start_inside_closed_AABB=bool(np.all((lo<=x[0])&(x[0]<=hi))),
        start_clearance_m=float(np.linalg.norm(x[0]-np.clip(x[0],lo,hi))),start_position_scene_m=x[0].tolist(),
        exact_segments=len(h),expanded_segments=len(hm),
        exact_entry_exit_s=span,expanded_entry_exit_s=margin,
        first_real_s=span[0][0] if span else None,last_real_s=span[-1][1] if span else None,
        first_expanded_s=margin[0][0] if margin else None,last_expanded_s=margin[-1][1] if margin else None,
        native_time_inside_or_on_s=sum(v-u for u,v in span),native_time_inside_expanded_s=sum(v-u for u,v in margin),
        max_inward_face_distance_m=inward,deepest_time_s=deep_time,
        min_euclidean_clearance_m=float(dist[ix]),min_distance_time_s=float(t[ix]+(t[ix+1]-t[ix])*when[ix]))


def main():
    # Crossing segment with both endpoints outside; margin-only corner where Euclidean > expansion.
    x=np.array([[-2.,0.,0.],[2.,0.,0.]])
    simple=analyze_object(x,np.array([0.,1.]),np.full(3,-1.),np.ones(3))
    assert simple["exact_entry_exit_s"]==[[.25,.75]] and simple["max_inward_face_distance_m"]==1.
    edge=analyze_object(x+np.array([0,1.008,1.008]),np.array([0.,1.]),np.full(3,-1.),np.ones(3))
    assert edge["classification"]=="margin_only" and np.isclose(edge["min_euclidean_clearance_m"],np.sqrt(2)*.008)
    prescribed=read(SOURCE/"design.json")
    summary=read(SOURCE/"summary.json");by=[]
    classes=["clear","margin_only","boundary_contact_only","penetration"]
    for clip,arm in prescribed["order"]:
        p=SOURCE/"cases"/f"{clip}-{arm}";v=p/"vision";key=clip+"/"+arm
        if (p/"failed-exit-code.txt").exists():
            by.append(dict(clip=clip,arm=arm,classification="acquisition_failed"));continue
        scene=read(v/"controller.json")["scene"]
        with np.load(p/"physics/trajectory.npz") as z:
            t=z["time_s"];x=(z["camera_position_m"][0]-scene["world_origin_m"])@scene["scene_to_world_R"]
        objects={}
        for o in scene["objects"]:
            item=analyze_object(x,t,np.array(o["min_m"]),np.array(o["max_m"]))
            if item["expanded_segments"]:
                earlier=summary["cases"][key]["physics"]["optical_object_clearance_1cm_violations"][o["name"]]
                assert earlier["segments"]==item["expanded_segments"]
            objects[o["name"]]=item
        category=max((o["classification"] for o in objects.values()),key=classes.index)
        by.append(dict(clip=clip,arm=arm,classification=category,objects=objects))
    arms={}
    for arm in prescribed["arms"]:
        rr=[r for r in by if r["arm"]==arm]
        cases=[r for r in rr if "objects" in r]
        touching=[v for r in cases for v in r["objects"].values() if v["exact_segments"]]
        arms[arm]=dict(counts=dict(Counter(r["classification"] for r in rr)),
            start_inside_shapes=sum(v["start_inside_closed_AABB"] for r in cases for v in r["objects"].values()),
            peak_inward_m=max(v["max_inward_face_distance_m"] for r in cases for v in r["objects"].values()),
            first_contact_s=min(v["first_real_s"] for v in touching) if touching else None,
            max_duration_inside_single_object_s=max(v["native_time_inside_or_on_s"] for r in cases for v in r["objects"].values()),
            affected_shapes=dict(Counter(k for r in cases for k,v in r["objects"].items() if v["exact_segments"])))
    out=dict(method="native piecewise-linear optical-center motion; closed static rectangular solids; slab entry/exit; expanded box = 1cm L-infinity. Exact piecewise-quadratic Euclidean clearance; maximum min-distance to six faces over continuous intersection; tolerance 1e-9m distinguishes positive interior from tangency.",arms=arms,routes=by)
    (ROOT/"archived-geometry.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    msg=["# Пересечение виртуальных объектов на зарегистрированных траекториях","","Проверены 49 доступных 30-секундных физических записей и все нативные сегменты с шагом 5 мс. Исходная точка — оптический центр; поверхности предметов заданы их прямоугольными объёмами. Увеличение каждого размера на 1 см в обе стороны измеряется вдоль осей сцены.","","| Вход | Пригодные по предметам | Только в 1-см слое | Касание без проникновения | Реальное проникновение точки | Нет записи | Максимальная глубина, см | Самое раннее пересечение, с |","|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k,v in arms.items():
        c=v["counts"]
        msg.append(f"| {k} | {c.get('clear',0)} | {c.get('margin_only',0)} | {c.get('boundary_contact_only',0)} | {c.get('penetration',0)} | {c.get('acquisition_failed',0)} | {100*v['peak_inward_m']:.3f} | {v['first_contact_s']:.3f} |")
    msg+=["","Глубина — расстояние из внутренней точки до ближайшей грани; максимум рассчитан по всей непрерывной части сегмента, включая пересечения шести линейных функций расстояния. Точные времена входа, выхода, начальная координата, минимальный евклидов зазор, длительность и результат по каждому предмету приведены в [archived-geometry.json](archived-geometry.json). Пересечение мысленной оптической точки и объекта сцены само по себе не устанавливает контакт робота с материальным препятствием.",""]
    (ROOT/"ARCHIVED_GEOMETRY.md").write_text("\n".join(msg))
    print(arms)


if __name__=="__main__":
    main()
