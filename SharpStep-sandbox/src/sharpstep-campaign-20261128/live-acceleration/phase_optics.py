import json
from pathlib import Path
import numpy as np
from optics import HERE,TRACK,RGB,Fast,torch,filter_rgb,get_json,rgb,track,report
class PhaseMask:
    def __init__(self,fast,ids):
        self.fast=fast;self.ids=iter(ids)
    def apply(self,raw,prev,pose,budget):
        i=next(self.ids);center=(i+.5)/30
        tick=np.ceil((center+.010-1e-9)*200)/200
        deadline=(np.floor(tick*50+1e-8)+1)/50
        if deadline-tick>=.020-1e-8:
            return self.fast.apply(raw,prev,pose,budget)
        return filter_rgb(raw,1000,20),0
if __name__=='__main__':
    torch.set_num_threads(1)
    fast=Fast();fast.load_selector()
    design=get_json(RGB/'design.json')
    out=HERE/'phase-optics';out.mkdir(exist_ok=True)
    docs={}
    for row in design['clips']:
        k=row['clip_id'];file=out/f'{k}.json'
        if not file.is_file():
            d=dict(rgb=rgb(k,PhaseMask(fast,design['frame_ids']),12),
                   tracks=track(k,PhaseMask(fast,[f for j in (24,69,114) for f in range(j,j+12)]),12))
            file.write_text(json.dumps(d,allow_nan=False)+'\n')
        docs[k]=get_json(file)
    (HERE/'phase-optics.json').write_text(json.dumps(report(docs),indent=2,allow_nan=False)+'\n')
