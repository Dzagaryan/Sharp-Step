"""Paired cluster statistics for registered end-to-end and optical comparisons."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import beta,t

ROOT=Path(__file__).resolve().parent
ARMS=("Sm6","Sm6x","Pm6","Pm6x")
PAIRS=(("Sm6","Sm6x"),("Pm6","Pm6x"),("Sm6x","Pm6x"))


def p95(a):
    f=np.asarray(a).flatten()
    return float(np.partition(f,math.ceil(.95*len(f))-1)[math.ceil(.95*len(f))-1])


def cluster_q(values,counts):
    # Order statistic with each frame carrying the multiplicity of its route.
    n,frames=values.shape
    order=np.argsort(values,axis=None,kind="stable")
    sorted_age=values.flat[order]
    state_ids=order//frames
    rank=math.ceil(.95*n*frames)
    result=[]
    for start in range(0,len(counts),128):
        c=counts[start:start+128]
        weights=c[:,state_ids]
        where=np.argmax(np.cumsum(weights,axis=1,dtype=np.int16)>=rank,axis=1)
        result.extend(sorted_age[where])
    return np.array(result)


def exact_ci(x,n):
    return [0. if x==0 else float(beta.ppf(.025,x,n-x+1)), 1. if x==n else float(beta.ppf(.975,x+1,n-x))]


def interval(a):
    if not len(a):
        return dict(n=0,mean=None,ci95=None)
    mean=float(np.mean(a))
    margin=t.ppf(.975,len(a)-1)*np.std(a,ddof=1)/np.sqrt(len(a)) if len(a)>1 else np.nan
    return dict(n=len(a),mean=mean,ci95=[float(mean-margin),float(mean+margin)] if len(a)>1 else None)


def run(R,seed=714023):
    n=len(R)
    rng=np.random.default_rng(seed)
    draws=rng.integers(n,size=(20_000,n))
    counts=np.stack([(draws==i).sum(axis=1) for i in range(n)],axis=1).astype("i2")
    output={}
    for kind in ("stop","go"):
        vals={};boots={};summary={};pairs={}
        for arm in ARMS:
            rows=[route[f"{arm}/{kind}"] for route in R]
            vals[arm]=np.asarray([[np.inf if v is None else v for v in row["common_age_ms"]] for row in rows],dtype=float)
            v=vals[arm]
            ph=cluster_q(v,np.ones((1,n),dtype="i2"))
            assert ph[0]==p95(v)
            boots[arm]=cluster_q(v,counts)
            for k in (0,1,2,99,590):assert boots[arm][k]==p95(v[draws[k]])
            q=[r["quality"] for r in rows]
            summary[arm]=dict(common_p95_ms=p95(v),own_p95_ms=p95(v)+6,assigned=v.size,
                on_period=int(np.sum(v<=1000/30)),ack=int(np.sum(np.isfinite(v))),
                before_6ms=int(sum(x<=6 for r in rows for x in r["final_to_publication_ms"])),
                publication_p95_ms=p95([x for r in rows for x in r["final_to_publication_ms"]]),
                recognized=sum(r["stop"] is not None for r in rows),timely=sum(r["timely"] for r in rows),
                positive=sum(r["positive"] for r in rows),twins=sum(r["exact_twin"] for r in rows),
                false=sum(bool(r["false_frames"]) for r in rows),real_actors=sum(r["actor_count"] for r in rows),
                supported=sum(qi["eligible"]>0 for qi in q),points=sum(qi["eligible"] for qi in q),
                quality={k:interval([qi["scores"]["available"][k] for qi in q if qi["scores"]["available"][k] is not None])
                         for k in ("epe","retention","full_db","crop_db")})
        for ref,test in PAIRS:
            q=np.array([p95(rv)-p95(tv) for rv,tv in zip(vals[ref],vals[test],strict=True)])
            leave_one_out=[p95(np.delete(vals[ref],i,axis=0))-p95(np.delete(vals[test],i,axis=0)) for i in range(n)]
            distribution=boots[ref]-boots[test]
            assert np.isfinite(distribution).all()
            lo,hi=np.quantile(distribution,[.025,.975],method="inverted_cdf")
            lower=np.quantile(distribution,.05/3,method="inverted_cdf")
            num=int(np.count_nonzero(q>=5))
            qdiff={k:[] for k in ("epe","retention","full_db","crop_db")}
            same_population=0
            for route in R:
                a,b=(route[f"{x}/{kind}"] for x in (ref,test))
                matched = (a["quality"]["reference_sha"]==b["quality"]["reference_sha"] and
                           a["quality"]["eligible"]==b["quality"]["eligible"])
                same_population += int(matched)
                for key,arr in qdiff.items():
                    av,bv=[r["quality"]["scores"]["available"][key] for r in (a,b)]
                    if matched and av is not None and bv is not None:
                        arr.append((av-bv) if key=="epe" else (bv-av))
                if ref.rstrip("x")==test.rstrip("x"):
                    if a["hashes"]==b["hashes"]:
                        assert a["pre_event_images"]==b["pre_event_images"]
                        assert a["restored_stream_sha"]==b["restored_stream_sha"]
            pairs[f"{ref}/{test}"]=dict(point=p95(vals[ref])-p95(vals[test]),ci95=[float(lo),float(hi)],
                same_optical_population=same_population,simultaneous_lower=float(lower),individual_5ms=num,individual_5ms_ci95=exact_ci(num,n),
                individual_median=float(np.median(q)),individual_min=float(np.min(q)),individual_effects=q.tolist(),
                leave_one_out_range=[min(leave_one_out),max(leave_one_out)],quality={k:interval(v) for k,v in qdiff.items()})
        fastest=np.minimum(boots["Sm6"],boots["Sm6x"])-boots["Pm6x"]
        output[kind]=dict(arms=summary,contrasts=pairs,
            backend_5ms=all(pairs[f"{ref}/{test}"]["simultaneous_lower"]>=5 for ref,test in PAIRS[:2]),
            command_vs_best_sensor=dict(point=min(p95(vals["Sm6"]),p95(vals["Sm6x"]))-p95(vals["Pm6x"]),
                lower=float(np.quantile(fastest,.05/3,method="inverted_cdf"))))
    return output


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--routes",type=Path,default=ROOT/"routes")
    ap.add_argument("--output",type=Path,default=ROOT/"results.json")
    ap.add_argument("--fixture",action="store_true")
    args=ap.parse_args()
    if args.fixture:
        v=np.arange(36).reshape(3,12)
        ct=np.array([[3,0,0],[1,1,1],[0,2,1],[0,0,3]])
        np.testing.assert_array_equal(cluster_q(v,ct),[p95(np.repeat(v,c,axis=0)) for c in ct])
        print("Nearest rank and route-multiplicity fixtures passed.")
        return
    paths=sorted(args.routes.glob("*.json"))
    assert len(paths)==12
    data=[json.loads(p.read_text()) for p in paths]
    result=dict(routes=[p.stem for p in paths], **run(data))
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
