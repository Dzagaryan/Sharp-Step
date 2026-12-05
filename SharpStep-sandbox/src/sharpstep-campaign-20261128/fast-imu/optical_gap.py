"""Post-hoc matched comparison to the archived decoder fed the true camera track."""
import csv
from collections import defaultdict

import numpy as np
from motion import HERE, PORTS, PHASES, read, write
from score import TRAINING, describe


def main():
    truth = {(r["clip"],r["frame"]):r["metrics"]["cal_truth"]
             for r in read(TRAINING/"noisy-calibrated.json")}
    with (HERE/"frames.csv").open() as f:
        rows = list(csv.DictReader(f))
    out = {}
    for pr in PORTS:
        for ph in PHASES:
            for mode in ("sensor","plan"):
                selected = [r for r in rows if (r["profile"],r["phase"],r["mode"])==(pr,ph,mode)]
                assert len(selected)==54
                groups = defaultdict(list)
                for r in selected:
                    y = truth[r["clip"],int(r["frame"])]
                    v = np.array([float(r["psnr"]),float(r["ssim"])])
                    groups[r["family"]].append(np.array(y)-v)
                diff=np.stack([np.mean(v,axis=0) for v in groups.values()])
                out[f"{pr}-{ph}-{mode}"] = dict(psnr=describe(diff[:,0]),ssim=describe(diff[:,1]))
    write(HERE/"optical-gap.json",out)


if __name__=="__main__":
    main()
