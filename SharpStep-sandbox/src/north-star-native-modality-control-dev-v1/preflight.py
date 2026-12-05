import json,time
from pathlib import Path
from unittest.mock import patch
import numpy as np
from ingress import Ingress
from native import Camera,H
import sys
sys.path.insert(0,str(H.parent/'north-star-wide-modality-forecast-dev-v1'))
import features
def main():
    spec=features.read(features.A/'design.json')['clips'][0];old=features.examples('DEV',spec['clip_id']);p=features.A/'cases'/(spec['clip_id']+'-base');ap=features.read(p/'branch.json')['applied']
    with np.load(p/'actors.npz') as a,np.load(p/'images.npz') as im,np.load(p/'physics/trajectory.npz') as ph:
        cmd=a['body_request'];js=a['joint_target'];imgs=im['enhanced'];t=ph['time_s'];imu=ph['imu'][0];q=ph['joints'][0];ft=ph['contacts_n'][0]
    counts={}
    for arm in ('RJ','RS','RSJ'):
        h=Ingress(arm);n=0
        with patch('ingress.time.monotonic',return_value=2.0):
            for j,tt in enumerate(t):
                if h.sensors is not None:h.sensors.push(tt,imu[j,:3],imu[j,3:],q[j,:12],q[j,12:],ft[j])
                if j%4 or j//4>=len(ap):continue
                k=j//4;rec=ap[k];i=rec['selected']
                if i is not None and i<=50:
                    m=features.marker(imgs[i]);out=h.features(k/50,m);exp=old[i]['x'].get(arm)
                    assert (out is None)==(exp is None)
                    if exp is not None:np.testing.assert_allclose(out[0],exp,rtol=0,atol=1e-10);n+=1
                if h.commands is not None:h.commands.push(k/50,1.,cmd[k],js[k])
        assert (h.sensors is None)==(arm=='RJ') and (h.commands is None)==(arm=='RS')
        counts[arm]=n
    (H/'preflight.json').write_text(json.dumps(counts,indent=2)+'\n')
if __name__=='__main__':main()
