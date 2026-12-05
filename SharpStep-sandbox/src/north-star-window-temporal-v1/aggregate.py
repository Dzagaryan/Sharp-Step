"""Paired inference on twelve three-branch initializations, with registered guard and factorial contrasts."""
from math import sqrt
from scipy.stats import t
from evaluate import ROOT, PRES, POSTS, BASELINES, CANDIDATE, METRICS, np,read,save

def stats(values):
    a=np.asarray(values,dtype=float)
    n=len(a);m=float(a.mean());se=float(a.std(ddof=1)/sqrt(n))
    return dict(n=n,mean=m,ci95=[m-float(t.ppf(.975,n-1))*se,m+float(t.ppf(.975,n-1))*se],
                lower95_simultaneous40=m-float(t.ppf(1-.05/40,n-1))*se)

def window(all_routes,start):
    ids=sorted(all_routes)
    rows=[[r["windows"][str(start)] for r in all_routes[k]] for k in ids]
    methods=[pre+"_"+post for pre in PRES for post in POSTS]+["GS8_motion_photon"]
    means={};grand={}
    for k in methods:
        arm={}
        for metric in METRICS:
            v=[]
            for group in rows:
                values=[r["arms"][k][metric] for r in group]
                v.append(float(np.mean(values)) if all(x is not None for x in values) else np.nan)
            arm[metric]=np.asarray(v)
        means[k]=arm
        grand[k]={metric:stats(a[np.isfinite(a)]) for metric,a in arm.items()}
    def effect(a,b):
        d={}
        for metric in METRICS:
            x=(means[a][metric]-means[b][metric])*(-1. if metric=="epe" else 1.)
            d[metric]=x
        return d
    def get(est):return {k:stats(x[np.isfinite(x)]) for k,x in est.items()}
    comparisons={k:get(effect(CANDIDATE,k)) for k in BASELINES}
    contrast_defs={"pre_at_photon":("C_active_photon","S_photon"),"pre_at_temporal":(CANDIDATE,"S_temporal"),
       "post_at_S":("S_temporal","S_photon"),"post_at_C":(CANDIDATE,"C_active_photon"),
       "together":(CANDIDATE,"S_photon"),"oracle_at_C":("C_active_oracle","C_active_photon"),
       "oracle_at_S":("S_oracle","S_photon"),"C_oracle_vs_causal":("C_active_oracle",CANDIDATE),
       "C_vs_S_oracle":("C_active_oracle","S_oracle")}
    contrasts={k:effect(*v) for k,v in contrast_defs.items()}
    contrasts["interaction"]={k:contrasts["pre_at_temporal"][k]-contrasts["pre_at_photon"][k] for k in METRICS}
    strong=min(BASELINES,key=lambda k:grand[k]["epe"]["mean"])
    all_eligible=all(r["eligible"]>0 for g in rows for r in g)
    gates={}
    for k,m in comparisons.items():
        gates[k]={metric:m[metric]["lower95_simultaneous40"]>v if metric=="epe" else m[metric]["lower95_simultaneous40"]>=v
                  for metric,v in {"epe":.020,"retention":-.03,"crop":-.10,"full":-.10}.items()}
    return dict(start=start,warm_previous=min(start-30,2),supported_cases=sum(r["eligible"]>0 for g in rows for r in g),
                eligible=sum(r["eligible"] for g in rows for r in g),supported_complete_triplets=sum(all(r["eligible"]>0 for r in g) for g in rows),
                by_route={rid:{k:{m:(float(a[i]) if np.isfinite(a[i]) else None) for m,a in vals.items()}
                             for k,vals in means.items()} for i,rid in enumerate(ids)},methods=grand,comparisons=comparisons,
                factorial={k:get(v) for k,v in contrasts.items()},best_EPE_competitor=strong,
                oracle_vs_strongest=get(effect("C_active_oracle",strong)),gate_details=gates,
                conservative_practical_gate=bool(all_eligible and all(all(g.values()) for g in gates.values())))

def main():
    cases=[read(p) for p in sorted((ROOT/"scores").glob("*.json"))]
    groups={}
    for r in cases:groups.setdefault(r["case"].rsplit("-",1)[0],[]).append(r)
    assert len(cases)==36 and len(groups)==12 and all(len(v)==3 for v in groups.values())
    save(ROOT/"results.json",dict(windows={str(i):window(groups,i) for i in (36,30)},
            same_shutter_legacy_frame_outputs=sum(r["legacy_equal_frame_pairs"] for r in cases)))
if __name__=="__main__":main()
