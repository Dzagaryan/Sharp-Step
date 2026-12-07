"""Audit per-frame deployment versus cached validation and report RGB8 rounding differences."""
from pathlib import Path
import numpy as np
import torch
from restore import RobotRestorer
from study_data import Inputs, HERE, ARMS, FLAGS, predictor, motion_maps, save_json
from screen import SEEDS

def main():
    val=Inputs("validation"); records=[]
    for arm in ARMS:
        m=RobotRestorer("gyro",arm,SEEDS[0])
        for i,j in val.hard[::13]:
            r=val.routes[i];motion=Path(r.r["motion"]);center=(r.r["ids"][j]+.5)/30
            rec=m.open(motion,motion.parents[1]/"wire.json")
            out=m(r.x[j],rec,center)
            a,y=val.batch([(i,j,0,0)],arm)
            path_max=0.
            if rec:
                obs=rec.frame(center,m.use_c,m.use_p)
                np.testing.assert_array_equal(obs["s"][0],r.s[j])
                if m.use_c:np.testing.assert_array_equal(obs["c"][0],r.c[j])
                np.testing.assert_array_equal(obs["gyro"][0],r.g[j])
                path=motion_maps(predictor("feature",-1)(obs["s"],obs.get("c",np.zeros((1,10,21),"f4")),obs["gyro"],FLAGS["off"]),False)
                path_max=float(np.max(np.abs(path-val.paths[i][j])))
            with torch.inference_mode(): ref=m.net(*a)[0].mul(255).clamp(0,255).round().byte().permute(1,2,0).cpu().numpy()
            diff=np.abs(out.astype(int)-ref.astype(int))
            assert diff.max()<=1 and np.mean(diff!=0)<.0002,(arm,i,j,diff.max(),(diff!=0).mean())
            records.append(dict(arm=arm,route=r.r["key"],frame=r.r["ids"][j],max_rgb8_difference=int(diff.max()),
                                different_values=int(np.count_nonzero(diff)),max_homography_difference=path_max))
    save_json(HERE/"diagnostics"/"deployment-replay.json",records)
    print("Maximum",max(r["max_rgb8_difference"] for r in records),"max different values",max(r["different_values"] for r in records))
if __name__=="__main__":main()
