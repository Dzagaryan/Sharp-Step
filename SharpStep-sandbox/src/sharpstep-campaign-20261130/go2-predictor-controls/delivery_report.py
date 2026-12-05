from pathlib import Path
import json
import numpy as np
from evaluate import interval
from features import HERE, BASE


def main():
    cfg=json.loads((HERE/"frozen.json").read_text())
    first=json.loads((HERE/"frozen-before-empty-prefix.json").read_text())
    assert cfg["sha256"]==first["sha256"] and cfg["selection"]==first["selection"] and cfg["validation"]==first["validation"]
    values=np.load(HERE/"traces.npz")
    clock=json.loads((HERE/"received/clock.json").read_text())
    ws=[w for w in json.loads((BASE/"go2-motor-pixels/design.json").read_text())["windows"] if w["split"]=="test"]
    assert len(ws)==len(clock)==367
    blocks=np.array([v["block"] for v in ws])
    timings={k:np.array([clock[str(w["j"])][k] for w in ws]) for k in next(iter(clock.values()))}
    costs={k:dict(p50=float(np.median(v)),p95=float(np.quantile(v,.95)),max=float(np.max(v))) for k,v in timings.items()}
    result={}
    for h in (20,50):
        cap=np.array([(w["t"][3 if h==20 else 4]-w["clock"])*1000 for w in ws])
        on=timings["age_ms"]<=cap
        errors={};same=0;worst=0;idcount=0;labels=0
        for w in ws:
            j=w["j"]
            with np.load(HERE/"received"/f"{j}.npz") as r,np.load(BASE/"go2-early-pixel-ipc/residual/records/test"/f"{j}.npz") as truth:
                np.testing.assert_array_equal(r["past_id"],truth["past_id"])
                idx=truth["ids"+str(h)];y=truth["obs"+str(h)]
                idcount+=len(r["past_id"]);labels+=len(idx)
                for k in r:
                    if not k.startswith(f"{h}_"): continue
                    e=.4*np.linalg.norm(r[k][idx]-y,axis=1)
                    errors.setdefault(k.split("_",1)[1],[]).append(np.mean(e) if len(e) else np.nan)
                a,b=r[f"{h}_routed"],r[f"{h}_routed_no_last_pub"]
                same+=int(np.array_equal(a,b))
                worst=max(worst,float(np.max(np.abs(a-b),initial=0)))
        errors={k:np.array(v) for k,v in errors.items()}
        for name,offline in (("routed","legs_recent"),("previous","previous"),("fresh","legs"),("wheels_only","wheel_packet_own"),("prior_copy_trained","one_packet")):
            np.testing.assert_allclose(errors[name],values[f"{h}_{offline}"],rtol=0,atol=2e-5,equal_nan=True)
        deltas={peer:interval(v-errors["routed"],blocks) for peer,v in errors.items() if peer!="routed"}
        peers=("previous","wheels_only","prior_copy_trained","routed_no_last_pub")
        ok=np.isfinite(errors["routed"])
        sums=np.array([[np.nansum((errors[k]-errors["routed"])[blocks==i]) for k in peers] for i in np.unique(blocks)])
        cnt=np.array([np.sum(ok[blocks==i]) for i in np.unique(blocks)])
        weights=np.random.default_rng(595544).multinomial(len(cnt),np.full(len(cnt),1/len(cnt)),24000)
        dist=((weights@sums)/(weights@cnt)[:,None]).min(axis=1)
        result[h]={"on_time":int(on.sum()),"n":len(on),"anchors":idcount,"verified":labels,"has_goal":int(ok.sum()),
                   "identical_to_previous_pub":same,"max_xy_change_to_previous_pub_px480":worst,
                   "errors":{k:interval(v,blocks) for k,v in errors.items()},"gains_to_routed":deltas,
                   "strongest_available_control":{"methods":peers,"gain":float((sums.sum(axis=0)/cnt.sum()).min()),
                                                  "ci":np.quantile(dist,[.025,.975]).tolist()},
                   "common_on_time_coverage":int((ok&on).sum()),
                   "timely_routed_gain_to_previous":interval((errors["previous"]-errors["routed"])[on],blocks[on])}
    (HERE/"delivery-results.json").write_text(json.dumps({"timing_ms":costs,"horizons":result,
        "empty_prefix_repair":"identical fitted weights, validation scores and selection after replay fix"},indent=1,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
