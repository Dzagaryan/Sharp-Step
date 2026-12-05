"""Upper bound for a command intervention that preserves the sensor policy outside its window."""
import csv
from collections import defaultdict
import numpy as np
from policy import HERE, choices, describe, motion


def main():
    thresholds=motion.read(HERE/"thresholds.json")["full"]
    rows=list(csv.DictReader((HERE/"train.csv").open()))
    packets={clip:motion.packet(motion.DEV/"physical"/clip) for clip in {r["clip"] for r in rows}}
    buckets=defaultdict(list)
    count=eligible=changed=0
    for r in rows:
        packet=packets[r["clip"]]
        c=np.array([(int(r["frame"])+.5)/30])
        cut=motion.cutoffs(c,"pre")
        visible=bool(np.any(motion.plan_features(c,cut,np.array([packet["packet"]["yaw_rad_s"]+1]),packet)))
        row={k:float(v) if k not in ("family","clip") else v for k,v in r.items()}
        decisions=choices(row,thresholds)
        base=row["psnr"+str(decisions["sensor"])]
        oracle=row["psnr"+str(decisions["oracle"])]
        diff=(oracle-base) if visible else 0.
        buckets[row["family"]].append(diff)
        eligible+=int(visible)
        changed+=int(decisions["sensor"]!=decisions["plan"])
        count+=1
        if not visible:assert decisions["sensor"]==decisions["plan"]
    grouped={k:float(np.mean(v)) for k,v in buckets.items()}
    motion.write(HERE/"headroom.json",dict(all_frames=count,eligible_plan_window=eligible,changed_decisions=changed,
                 eligible_fraction=eligible/count,eligible_mean_possible_db=sum(map(sum,buckets.values()))/eligible,
                 full_stream_possible_db=describe(list(grouped.values())),by_family=grouped))


if __name__=="__main__":
    main()
