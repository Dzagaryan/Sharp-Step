import json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;corpus=HERE.parent/'go2-gs-corpus-v1'
data={}
for v in json.loads((corpus/'manifest.json').read_text())['clips']:
    if v['split']!='train':continue
    with np.load(corpus/v['frames']) as z:
        im=z['target'][[24,96],:,:,1];data[v['clip_id']]=np.quantile(im.reshape(2,-1),.90,axis=1).tolist()
assert len(data)==40
(HERE/'calibration.json').write_text(json.dumps(dict(train_frames=80,q90_green=float(np.median(list(data.values()))),case_q90=data),indent=2)+'\n')
