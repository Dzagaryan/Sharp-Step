"""Назначения и моменты не зависят от исходов прошлых или будущих seed."""
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parent
prior = json.loads((ROOT.parent / "north-star-fresh-gs20-motion-dev-v1/design.json").read_text())
design = {k:prior[k] for k in ("width","height","fps","sample_hz","control_hz","warmup_s","duration_s","camera_offset_m","observer_transport_ms","train_q75_px192","subframes","light_electrons_per_white_8ms")}
rng = np.random.default_rng(261126137)
seeds = rng.choice(np.arange(1360000,1390000),3,replace=False)
clips = []
for i,(surface,seed,sign) in enumerate(zip(("flat","wave","uneven"),seeds,(1,-1,1),strict=True),1):
    g = np.random.default_rng(int(seed))
    position = {axis:round(float(g.uniform(-extent,extent)),6) for axis,extent in (("x",.30),("y",.30),("yaw",.2))}
    yaw = .78 * sign
    family = f"turn-{i:02}"
    common = [[-2,0,0,0],[.32,0,0,0],[.72,.32,0,0],[.82,.4,0,yaw],[2.20,.4,0,yaw],[2.55,.4,0,0],[3.05,0,0,0],[5.,0,0,0]]
    for branch,multiplier in (("keep",1),("zero",0),("reverse",-1)):
        clips.append(dict(clip_id=f"{family}-{branch}",family=family,branch=branch,seed=int(seed),scene_seed=int(seed)+1000000,surface=surface,profile="turn-preview",split="fresh-development",initial_pose=position,command_waypoints=common,heading_target=None,packet=dict(plan_id=0,issued_sim_s=1.56,apply_sim_s=1.62,end_sim_s=2.1,yaw_rad_s=round(yaw*multiplier,2)),prefix_yaw_rad_s=yaw))
design.update(master_seed=261126137,clips=clips,exposures_ms=[2,4,8,10,20],frames=150,primary_window=list(range(48,60)))
(ROOT/"design.json").write_text(json.dumps(design,indent=2)+"\n")
