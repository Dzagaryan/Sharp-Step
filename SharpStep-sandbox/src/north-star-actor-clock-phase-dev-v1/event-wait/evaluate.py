"""Integrate first-evidence receipt times across a shared external event clock."""
import hashlib
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
LEFT,RIGHT=.4,1.8
LIMIT=1000/30
DOSES={"any":1,"half":12,"full":24}


def load(case):
    events=json.loads((case/"events.json").read_text())
    with np.load(case/"vision/frames.npz") as z:
        sub=z["subframe_s"]
        centers=z["centers_s"]
        images=z["enhanced"]
    with np.load(case/"vision/motor-rgb.npz") as z:
        ids=z["frame_id"]
        hashes=[hashlib.sha256(a).hexdigest() for a in z["rgb"]]
    actions=[a for a in events["acts"] if a["selected"] is not None]
    lookup={a["selected"]:a for a in actions}
    assert len(actions)==len(lookup)==len(ids)==72 and sub.shape==(72,24)
    assert np.all(np.diff(sub.ravel())>0)
    for h,i in zip(hashes,ids):
        assert h==hashlib.sha256(images[i]).hexdigest() and int(i) in lookup
    np.testing.assert_allclose(sub.mean(1),centers,rtol=0,atol=1e-8)
    with np.load(case/"wall-clock.npz") as z:
        t,wall=z["time_s"],z["host_s"]
    assert np.all(np.diff(t)>0) and np.all(np.diff(wall)>0)
    with np.load(case/"actors.npz") as z:
        ts,outputs=z["time_s"],z["raw_actor"]
    for i,a in lookup.items():
        assert abs(ts[a["tick"]]-a["sim"])<1e-7 and np.all(np.isfinite(outputs[a["tick"]]))
    native=np.array([lookup[i]["sim"] for i in range(72)])
    host=np.array([lookup[i]["applied_host"]-wall[0] for i in range(72)])
    assert np.all(np.diff(native)>0) and np.all(np.diff(host)>0)
    return sub,t,wall-wall[0],native,host


def distribution(widths,l,r):
    low=np.minimum(l,r)
    high=np.maximum(l,r)
    def cdf(v):
        part=np.divide(v-low,high-low,out=(v>=low).astype(float),where=high>low)
        return float(widths@np.clip(part,0,1)/widths.sum())
    def quantile(q):
        a,b=low.min(),high.max()
        for _ in range(70):
            m=(a+b)/2
            if cdf(m)<q:a=m
            else:b=m
        return float((a+b)/2)
    return {"mean_ms":float(widths@((l+r)/2)/widths.sum()),"median_ms":quantile(.5),
            "p95_ms":quantile(.95),"fraction_within_frame_period":cdf(LIMIT)}


def interval_clock(data,dose):
    sub,t,wall,native,host=data
    threshold=sub[:,-dose]
    knots=np.unique(np.r_[LEFT,RIGHT,threshold[(threshold>LEFT)&(threshold<RIGHT)],t[(t>LEFT)&(t<RIGHT)]])
    x,y=knots[:-1],knots[1:]
    i=np.searchsorted(threshold,(x+y)/2)
    assert max(i)<len(native)
    result={}
    dense_t=LEFT+(np.arange(round((RIGHT-LEFT)/.00005))+.5)*.00005
    # Independently evaluate all exposures for every midpoint, without threshold search.
    counts=np.zeros((len(dense_t),len(native)),dtype=np.uint8)
    for j in range(sub.shape[1]):
        counts+=sub[None,:,j]>=dense_t[:,None]
    assert (counts>=dose).any(axis=1).all()
    dense_i=np.argmax(counts>=dose,axis=1)
    for clock in ("sim","host"):
        if clock=="sim":
            start,end,grid=x,y,dense_t
            applied=native
        else:
            start,end,grid=(np.interp(a,t,wall) for a in (x,y,dense_t))
            applied=host
        d=distribution(y-x,(applied[i]-start)*1000,(applied[i]-end)*1000)
        g=(applied[dense_i]-grid)*1000
        # The receipt time jumps at a temporal boundary. The midpoint grid is secondary only.
        assert abs(d["mean_ms"]-g.mean())<.03
        assert abs(d["p95_ms"]-np.quantile(g,.95))<.10
        assert abs(d["fraction_within_frame_period"]-np.mean(g<=LIMIT))<.002
        result[clock]=d
    return result


def paired(base,shift,dose):
    a=base[0][:,-dose]
    b=shift[0][:,-dose]
    knots=np.unique(np.clip(np.r_[LEFT,RIGHT,a,b],LEFT,RIGHT))
    widths=np.diff(knots)
    t=(knots[1:]+knots[:-1])/2
    ai=np.searchsorted(a,t);bi=np.searchsorted(b,t)
    gains=np.rint((base[3][ai]-shift[3][bi])*1000).astype(int)
    return {str(int(g)):float(widths[gains==g].sum()/(RIGHT-LEFT)) for g in np.unique(gains)}


def main():
    rows={}
    pairs={}
    for path in sorted((HERE.parent/"cases").iterdir()):
        if not path.is_dir():continue
        route,arm=path.name.rsplit("-",1)
        data=load(path);pairs.setdefault(route,{})[arm]=data
        rows[path.name]={name:interval_clock(data,n) for name,n in DOSES.items()}
    gains={}
    for route,arms in pairs.items():
        gains[route]={k:{label:paired(arms[k+"0"],arms[k+"p"],n) for label,n in DOSES.items()}
                      for k in ("hold","linear")}
    assert len(rows)==8 and len(gains)==2
    return {"external_interval_s":[LEFT,RIGHT],"reconstructed_motor_rgb":72*len(rows),"cases":rows,
            "earlier_by_native_ms_time_fractions":gains,"recognition_and_action_after_counterfactual_events":None}


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True)
    args=p.parse_args();args.output.write_text(json.dumps(main(),indent=2)+"\n")
