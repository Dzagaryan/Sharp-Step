"""Check inputs after the deadline are irrelevant and all paired images match."""
import csv
from collections import Counter
import hashlib

import numpy as np
from motion import (HERE, TEST, PORTS, PHASES, TOL, cutoffs, evaluate_head, features, load_heads,
                    load_streams, packet, plan_features, read, sensor, write)


def main():
    heads=load_heads()
    checked=0
    for spec in read(TEST/"design.json")["clips"]:
        clip=spec["clip_id"]
        work=TEST/"physical"/clip
        d=load_streams(work/"physics/trajectory.npz",0)
        rec=packet(work)
        for row in read(TEST/"scores"/f"{clip}.json")["rows"]:
            c=np.array([row["center"]])
            for pr,ph in heads:
                cut=cutoffs(c,ph)
                original=features(d,c,cut,pr)
                modified=dict(d)
                for field,lag in [("imu",PORTS[pr][1]),("joints",.020),("contacts_n",.005)]:
                    values=d[field].copy()
                    hidden=d["time_s"]+lag>cut[0]+TOL
                    values[hidden]=1000.0
                    modified[field]=values
                poisoned=features(modified,c,cut,pr)
                for x,y in zip(original,poisoned):
                    np.testing.assert_array_equal(x,y)
                cold=dict(rec,sim_s=float(cut[0]+1e-5))
                good,plan,gains=heads[pr,ph]
                b=sensor(original,good,gains)
                delta=evaluate_head(plan_features(c,cut,original[2],cold),plan)
                np.testing.assert_array_equal(b+delta,b)
                checked+=1
    with (HERE/"frames.csv").open() as f:
        rows=list(csv.DictReader(f))
    partitions=Counter((r["family"],r["profile"],r["phase"],r["mode"]) for r in rows)
    assert set(partitions.values())=={6}
    group={}
    for r in rows:
        k=(r["clip"],r["frame"],r["profile"],r["phase"])
        group.setdefault(k,{})[r["mode"]]=r
    assert len(group)==216
    for arms in group.values():
        assert len({r["raw_sha"] for r in arms.values()})==1
        assert arms["late"]["rgb_sha"]==arms["sensor"]["rgb_sha"]
    summary=read(HERE/"summary.json")["subsets"]["all"]
    confirmations={}
    for profile in PORTS:
        for ph in PHASES:
            gains={}
            for group_arms in group.values():
                plan,base=group_arms["plan"],group_arms["sensor"]
                if plan["profile"]==profile and plan["phase"]==ph:
                    gains.setdefault(plan["family"],[]).append(float(plan["psnr"])-float(base["psnr"]))
            estimate=float(np.mean([sum(v)/len(v) for v in gains.values()]))
            reported=summary[profile+"-"+ph]["psnr"]["gains_over_sensor"]["plan"]["mean"]
            np.testing.assert_allclose(estimate,reported,rtol=0,atol=1e-12)
            confirmations[profile+"-"+ph]=estimate
    checksums={}
    for name in ("frames.csv","clocks.csv","summary.json","weights.npz"):
        checksums[name]=hashlib.sha256((HERE/name).read_bytes()).hexdigest()
    write(HERE/"verification.json",dict(poisoned_future_checks=checked,
          matched_raw_and_late_image_groups=len(group),independent_score=confirmations,checksums=checksums))


if __name__=="__main__":
    main()
