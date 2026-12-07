"""Replay causal packet histories through the same command-line model used for individual frames."""
from pathlib import Path
import numpy as np
import torch
from restore import RobotRestorer
from study_data import HERE, ARMS, save_json
from screen import SEEDS
from extended_data import GeometryInputs

@torch.inference_mode()
def check():
    data = GeometryInputs("validation")
    records = []
    for arm in ARMS:
        model = RobotRestorer("control", arm, SEEDS[0])
        for i,j in data.hard[::13]:
            route = data.routes[i]
            frame = route.r["ids"][j]
            source = Path(route.r["motion"])
            recording = model.open(source,source.parents[1]/"wire.json")
            actual = model(route.x[j],recording,(frame+.5)/30)
            inputs,_ = data.batch([(i,j,0,0)],arm)
            expected = model.net(*inputs)[0].mul(255).clamp(0,255).round().byte().permute(1,2,0).cpu().numpy()
            delta = np.abs(actual.astype(int)-expected.astype(int))
            if delta.max()>1 or (delta!=0).mean()>=.0002:
                raise RuntimeError((arm,route.r["key"],frame,delta.max(),(delta!=0).sum()))
            records.append(dict(arm=arm,route=route.r["key"],frame=frame,max_rgb8_difference=int(delta.max()),different_channels=int((delta!=0).sum())))
    save_json(HERE/"diagnostics/optical-deployment-replay.json",records)
    print(len(records),"frames including all arms; largest RGB8 difference",max(x["max_rgb8_difference"] for x in records))
if __name__=="__main__":check()
