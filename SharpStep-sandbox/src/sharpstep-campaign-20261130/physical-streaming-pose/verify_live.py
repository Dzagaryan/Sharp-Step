import json,cv2,numpy as np
from scipy.spatial.transform import Rotation
from schedule_live import ROOT,OLDRES,write
from live_pose import LivePose,MODES
from streams import get_data
cv2.setNumThreads(1)
checks=[]
design=json.loads((OLDRES/'design.json').read_text())
for src in ('calibration','holdout'):
    old=[]
    for row in design[src]:
        if len(row['ids'])!=37:continue
        record=json.loads((OLDRES/'results'/src/src/f"{row['b']}-{row['i']}.json").read_text())
        status='raw' if record['raw']['ok'] else next((s[0] for s in record['non_neural']['stages'] if s[3]),'fail')
        if status in [s for s,_ in old]:continue
        old.append((status,row))
    for status,row in old:
        w=get_data(src,row)
        target=json.loads((OLDRES/'results'/src/src/f"{row['b']}-{row['i']}.json").read_text())
        for mode in ('raw','late','eager'):
            fit=LivePose(mode,w['rig'])
            for i,img in enumerate(w['L'][3:]):out=fit.push(img,w['R'][i][-1] if i in w['R'] else None)
            q,name=out
            expected=target['raw'] if mode=='raw' or target['raw']['ok'] else target['non_neural']['result']
            assert (q is None)==(not expected['ok']),(src,status,mode,expected,out)
            dev=0. if q is None else float(np.degrees((Rotation.from_rotvec(expected['pose']).inv()*q).magnitude()))
            assert dev<.001,(src,status,mode,dev)
            checks.append(dict(src=src,b=row['b'],i=row['i'],old=status,mode=mode,out=name,max_delta_deg=dev))
        print(src,status,flush=True)
write(ROOT/'equivalence.json',checks)
