"""Paired image quality of the gain actually accepted at each modeled shutter start."""
from pathlib import Path
import json
import numpy as np

HERE=Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def quant(x):
    return np.percentile(x,[50,95,99,100]).tolist()


def main():
    des=read(HERE.parents[1]/"cfa-camera-transfer/design.json")
    missions=[m for f in ("train","holdout") for m in sorted(des["folds"][f])]
    rng=np.random.default_rng(535594)
    weights=np.concatenate([rng.multinomial(4,np.full(4,.25),24000) for _ in range(2)],axis=1)/8
    results={}
    for readout,number in ((8,9),(16,3)):
        timing={}
        site={}
        for arm in ("two","headroom","800","1600","2000","12800"):
            means=[]
            samples=[]
            for mission in missions:
                paths=sorted((HERE/"receipts"/str(readout)/mission).glob("*.json"))
                assert len(paths)==number
                metrics=[]
                for path in paths:
                    actual=read(path)
                    gold=read(HERE/"scores"/mission/path.name)["jumps"]
                    if arm in actual:
                        route=actual[arm]
                        assert len(route)==12
                        prev=2000
                        for i,r in enumerate(route):
                            assert (r["mode"]==prev if not r["accepted"] else r["mode"]==route[i-1]["proposed_next"])
                            assert not r["accepted"] or route[i-1]["actual_margin_ms"]>=0
                            assert i or r["mode"]==2000
                            prev=r["mode"]
                        samples.append(route)
                        metrics.extend(p["compact_mse"] for p in route)
                    else:
                        metrics.extend(p["compact"][0] for p in gold[arm])
                means.append(float(np.mean(10*np.log10(255**2/np.asarray(metrics)))))
            site[arm]=means
            if samples:
                valid=[q for route in samples for q in route[1:]]
                producer=[q for route in samples for q in route[:-1]]
                timing[arm]=dict(frames=len(samples)*12,locks=len(valid),accept=sum(q["accepted"] for q in valid),
                    changed_from_offline=sum(q["mode"]!=q["offline_mode"] for run in samples for q in run),
                    receipt_ms_p50_p95_p99_max=quant([q["receipt_ms"] for q in producer]),
                    compute_ms_p50_p95_p99_max=quant([q["compute_ms"] for q in producer]),
                    margin_ms_p1_p50=np.percentile([q["actual_margin_ms"] for q in producer],[1,50]).tolist())
        peers=["headroom","800","1600","2000","12800"]
        best=max(peers,key=lambda k:np.mean(site[k]))
        diff=(weights@site["two"])-np.max([weights@site[k] for k in peers],axis=0)
        results[readout]=dict(timing=timing,site_means=site,best=best,
            two_minus_best_db=float(np.mean(site["two"])-np.mean(site[best])),ci=np.quantile(diff,[.025,.975]).tolist())
    (HERE/"receiver-results.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
