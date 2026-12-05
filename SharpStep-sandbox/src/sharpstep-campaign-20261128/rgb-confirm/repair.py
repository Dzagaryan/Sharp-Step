"""Apply the blind clearance rule to the geometry before rerendering identical starts."""
import json
from pathlib import Path
import pickle
import numpy as np
import capture
from score import ARCHIVE, SelectiveRestorer, load_model, score_route

HERE=Path(__file__).resolve().parent
REPAIR=HERE/"clearance-repair"
class ClearedScene(capture.Renderer):
    def __init__(self,motion_path,scene_seed,varied):
        super().__init__(motion_path,scene_seed,varied)
        old=json.loads((HERE/"geometry"/(motion_path.stem+".json")).read_text())
        for box,obj,gap in zip(self.boxes,self.scene["objects"],old["min_clearance_m"]):
            if gap<=0:
                shift=1.20*np.sign((box[1]+box[4])/2)
                box[[1,4]]+=shift
                for side in ("min_m","max_m"):
                    obj[side][1]+=shift

if __name__=="__main__":
    bad=[]
    for c in json.loads((HERE/"design.json").read_text())["clips"]:
        s=json.loads((HERE/"geometry"/(c["clip_id"]+".json")).read_text())
        if min(s["min_clearance_m"])<=0 or s["outside_room_ticks"]:
            bad.append(c)
    (REPAIR/"affected.json").write_text(json.dumps([c["clip_id"] for c in bad])+"\n")
    for what in ("motion","design.json"):
        link=REPAIR/what
        if not link.exists():
            link.symlink_to(Path("..")/what)
    capture.HERE=REPAIR
    capture.Renderer=ClearedScene
    model=SelectiveRestorer()
    blind=load_model(ARCHIVE/"blind.pt")
    with (ARCHIVE/"strength.pkl").open("rb") as f:
        blind_reg=pickle.load(f)["blind"]
    for c in bad:
        capture.capture(c)
        score_route(c,model,blind,blind_reg,REPAIR)
