"""Run the unchanged Photon GS2/8 decision with held-out actual paths and frozen forecasts."""
from audit import np, json, read, write, ROOT, TEST, METHODS, load, baseline, locks_for, yaw_curves, true_tracks
import tempfile
from photon_servo import PhotonServo
from collections import Counter


def main():
    specs=[s for s in read(TEST/"fork_confirmation_design.json")["pairs"] if s["maneuver"]=="turn"]
    out=[]
    with tempfile.TemporaryDirectory() as temp:
        optical=PhotonServo(temp,0,"sensor",36,capture="fixed8",restoration="photon_s",light=1000)
        points=optical.decoder.points[::36,::48]
        def past_threshold(two_poses):
            a,b=optical.pixel_positions(points,two_poses)
            return np.quantile(np.linalg.norm(a-b,axis=-1),.75)>=1.5
        for spec in specs:
            d=load(spec,False);e=d["event"];c=(np.ceil(e*30-.5-1e-9)+.5+np.arange(-2,12))/30.
            l=locks_for(c);s=baseline(d,c,l);p={"S":s}
            true=true_tracks(d,c,np.array([-.004,0.,.004]))
            for method in METHODS[1:]:
                with np.load(ROOT/f"head-{method}.npz") as model:
                    x=yaw_curves(d,c,l,method)
                    p[method]=s+((x/model["scale"])@model["weights"]).reshape(s.shape)
            for b in (0,1):
                for i,center in enumerate(c):
                    arms={m:(2 if past_threshold(optical.endpoints(v[b,i],8)) else 8) for m,v in p.items()}
                    arms["truth"]=2 if past_threshold(true[b,i][[0,2]]) else 8
                    out.append(dict(seed=spec["seed"],branch=("steady" if b==0 else "change"),j=i-2,
                                    gated_before_execution=bool(e-.06-1e-10<=l[i]<e-1e-10),choices=arms))
    def aggregate(rows):
        return dict(n=len(rows),short={m:sum(v["choices"][m]==2 for v in rows) for m in (*METHODS,"truth")},
             disagree_with_physical_rule={m:sum(v["choices"][m]!=v["choices"]["truth"] for v in rows) for m in METHODS},
             differs_from_S={m:sum(v["choices"][m]!=v["choices"]["S"] for v in rows) for m in METHODS[1:]},
             preview_differs_from_issued=sum(v["choices"]["preview60"]!=v["choices"]["issued"] for v in rows))
    obj=dict(all_main=aggregate([r for r in out if r["j"]>=0]),
             published_before_execution=aggregate([r for r in out if r["gated_before_execution"]]),decisions=out)
    write(ROOT/"schedule.json",obj)
    print(obj["all_main"],obj["published_before_execution"])


if __name__=="__main__":
    main()
