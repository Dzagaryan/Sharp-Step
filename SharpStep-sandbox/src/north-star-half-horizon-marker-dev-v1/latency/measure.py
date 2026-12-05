import argparse
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
PARTS=("center_to_recorded_close","close_to_render","render_to_post","post_to_ready","ready_to_selection","selection_to_12d")
def read(p):return json.loads(p.read_text())

def case(casepath, targets):
    name=casepath.name
    log=read(casepath/"events.json")
    checked=read(BASE/"scores"/(name+".json"))["frames"]
    with np.load(casepath/"wall-clock.npz") as z:
        epoch=float(z["epoch"]);native=z["time_s"];wall=z["host_s"]
    acts=log["acts"];polls=np.array([a["poll_host"] for a in acts]);done=np.array([a["applied_host"] for a in acts])
    assert np.all(np.diff(polls)>0) and np.all(np.diff(done)>0) and np.all(polls<=done)
    out=[]
    for f,ref in zip(log["frames"][:60],checked[:60],strict=True):
        i=f["frame"];t=ref["motor_tick"]
        assert t is not None and ref["i"]==i and acts[t]["selected"]==i
        close=int(np.argmin(np.abs(native-f["closed_native_s"])))
        assert abs(native[close]-f["closed_native_s"])<1e-9
        center=epoch+f["center_s"]
        bounds=[center,wall[close],f["rendered_host"],f["post_started"],f["ready_host"],polls[t],done[t]]
        intervals=1000*np.diff(bounds)
        assert intervals.min()>=-1e-6
        real=1000*(done[t]-center)
        assert abs(real-ref["common_ms"])<.001 and abs(intervals.sum()-real)<1e-6
        alternatives={}
        saved = bounds[4]-bounds[3]
        choices = {"actual_ready":bounds[4], "save_quarter_post":bounds[4]-.25*saved,
                   "save_half_post":bounds[4]-.5*saved, "save_three_quarters_post":bounds[4]-.75*saved,
                   "zero_post":bounds[3], "zero_adc_and_post":bounds[2], "at_recorded_close":bounds[1]}
        for key,earliest in choices.items():
            earliest_poll=np.searchsorted(polls,earliest,"left")
            assert earliest_poll<=t
            alternatives[key]=float(1000*(done[earliest_poll]-center))
        required = {}
        for cohort, target in targets.items():
            latest = int(np.searchsorted(done, center+target/1000, side="right")-1)
            # If no subsequent movable publication fits, values >1 record an unreachable frame under pure POST.
            required[cohort] = float(max(0.,(bounds[4]-polls[latest])/saved)) if latest>=0 else float("inf")
        out.append(dict(required_post_fraction=required,frame=i,age=float(real),intervals=intervals.tolist(),lower_fixed_clock=alternatives,
                        ready_slack=float(1000*(polls[t]-bounds[4]))))
    return out

def band(rows, cohort, target):
    age=np.array([x["age"] for x in rows])
    cut=float(np.quantile(age,.95,method="inverted_cdf"))
    tail=np.argsort(age)[-int(np.ceil(.05*len(age))):]
    v=np.array([x["intervals"] for x in rows])
    sums=v[tail].mean(axis=0)
    assert abs(sums.sum()-age[tail].mean())<1e-7
    need = np.array([r["required_post_fraction"][cohort] for r in rows])
    required = float(np.quantile(need,.95,method="inverted_cdf"))
    return dict(target_vs_hold_ms=target, minimum_uniform_post_saving_fraction_for_target=required,
                feasible_frames_at_full_elision=int((need<=1).sum()), frames=len(rows),p95=cut,tail_frames=len(tail),tail_mean=float(age[tail].mean()),
                mean_tail_components_ms=dict(zip(PARTS,map(float,sums))),
                p95_first_possible_motor_on_fixed_timeline={k:float(np.quantile([x["lower_fixed_clock"][k] for x in rows],.95,method="inverted_cdf")) for k in rows[0]["lower_fixed_clock"]},
                earlier_motor_possible_without_post=sum(x["lower_fixed_clock"]["zero_post"]<x["age"]-1e-4 for x in rows))

def main(out):
    prev=read(BASE/"results.json")
    targets={key:prev["cohorts"][root]["hold"]["primary"]["age_common_p95"]-5.
             for key,root in (("all","combined"),("prospective","new"))}
    cases={p.name:case(p,targets) for p in sorted((BASE/"cases").iterdir())}
    assert len(cases)==24 and all(len(x)==60 for x in cases.values())
    prefix=("half-prospect",)
    results={mode:{group:band([r for name,rows in cases.items() if name.endswith("-"+mode) and (group=="all" or name.startswith(prefix)) for r in rows],group,targets[group])
                   for group in ("all","prospective")} for mode in ("hold","half","linear")}
    for mode,r in results.items():
        for our,aggregate in (("all","combined"),("prospective","new")):
            expected=prev["cohorts"][aggregate][mode]["primary"]["age_common_p95"]
            assert abs(r[our]["p95"]-expected)<.001
    out.write_text(json.dumps(dict(cases={k:band(v,"all",targets["all"]) for k,v in cases.items()},modes=results),indent=2,allow_nan=False)+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,default=HERE/"results.json")
    main(p.parse_args().output)
