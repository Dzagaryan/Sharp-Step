"""Use the fixed independent natural-corner image evaluator on the new native trajectories."""
from pathlib import Path
import json
import numpy as np
from bank import HERE,OLD,original
import render_check as previous
from study import summ
previous.HERE=HERE
original.HERE=HERE

def run():
    previous.cv2.setNumThreads(1)
    with np.load(HERE/'test/predictions.npz') as z:
        predictions={}
        for i,k in enumerate(z['id']):
            for h in (20,50):
                prefix=str(h)+'_pose_'
                mid=z[prefix+'mid'][i];d=z[prefix+'delta'][i]
                predictions[k,h]=dict(policy_pose=z[prefix+'actual_policy'][i],hold_pose=z[prefix+'actual_hold'][i],
                                      nominal_prediction=mid-d,increment=2*d)
    spec=json.loads((HERE/'test/design.json').read_text())['clips'][::2]
    allrow=[r for s in spec for r in previous.scene('test',s,predictions)]
    res={}
    for h in (20,50):
        rows=[r for r in allrow if r['horizon_ms']==h]
        res[str(h)]={k:{field:summ([r[k][field] for r in rows]) for field in ('blind','informed','gain','wrong')}
                     for k in ('fixed_image','fixed_geometry','true_image','true_geometry')}
        res[str(h)]['counts']={k:sum(r[k] for r in rows) for k in ('total','visible','verified','fb_armpoints','fb_bad_armpoints')}
    (HERE/'test/image-check.json').write_text(json.dumps(dict(summary=res,families=allrow),indent=2)+'\n')
if __name__=='__main__':run()
