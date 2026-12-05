"""Check the previously fixed model on native and actually available camera histories."""
import subprocess
import sys
from collections import Counter
from pathlib import Path
from learning import *
from rgb import native_times,latest_pair,audit_pair,digest
sys.path.insert(0,str(FULL))
from transfers import confirm
from wall_verified import wall_case
from shared import lock_time

FRAME=36
LOCK=lock_time((FRAME+.5)/30)
WALL=RUNS/'north-star-window-live-v1'
CONF=RUNS/'north-star-preview-confirm-v1'

def observe_confirm(name):
    folder=CONF/'cases'/name/'vision'
    with np.load(folder/'photon-rgb.npz') as a:raw=a['noisy_rgb'][:FRAME]
    log=read(folder/'photon-stages.json')
    ms=[r['exposure_ms'] for r in log['frames'][:FRAME]]
    assert ms==[8]*FRAME
    for i,r in enumerate(raw):assert digest(r)==log['frames'][i]['noisy_rgb_sha256']
    nh=native_times(FRAME);nt=latest_pair(FRAME,nh,LOCK)
    host=np.array([r['wall_noisy_ready'] for r in log['frames'][:FRAME]]);clock=log['preparation'][str(FRAME)]['wall_prepare_start']
    ht=latest_pair(FRAME,host,clock)
    return dict(native_F8=audit_pair(raw,nt,nh,LOCK,ms),host_F8=audit_pair(raw,ht,host,clock,ms))


def observe_wall(name):
    out={}
    for arm in ('F8','S','C'):
        folder=WALL/'cases'/(name+'-'+arm+'-stop')/'vision'
        log=read(folder/'camera.json');lines=log['frames'][:FRAME]
        lock=log['preparations'][str(FRAME)]['host_prepare_s'];ms=[r['exposure_ms'] for r in lines]
        with np.load(folder/'camera.npz') as a:raw=a['raw_rgb'][:FRAME]
        for j,row in enumerate(lines):assert row['raw_sha']==digest(raw[j])
        actual=np.array([r['publish_after_wall_s'] for r in lines]);pair=latest_pair(FRAME,actual,lock)
        out['host_'+arm]=audit_pair(raw,pair,actual,lock,ms)
        if arm=='F8':
            assert ms==[8]*FRAME
            ticks=native_times(FRAME);ids=latest_pair(FRAME,ticks,LOCK)
            out['native_F8']=audit_pair(raw,ids,ticks,LOCK,ms)
    return out


def apply(kind,cases,model):
    old={r['case']:r for r in read(FULL/(kind+'.json'))['route']['cases']}
    ra={}
    for c in cases:
        name=c['case']
        histories=observe_confirm(name) if kind=='confirm' else observe_wall(name)
        for typ,h in histories.items():
            obs=augment(c,h);row=scored(model['params'],obs,old[name])
            ra.setdefault(typ,[]).append(row)
    save(HERE/(kind+'.json'),{key:dict(summary=describe(v),cases=v) for key,v in ra.items()})


def main(kind):
    subprocess.run(['sha256sum','--quiet','-c','model-freeze.sha256'],cwd=HERE,check=True)
    model=read(HERE/'model.json')
    if kind=='confirm': data=confirm()
    else:
        specs=read(WALL/'design.json')['clips']
        data=[wall_case(s,br) for s in specs for br in ('left','right','straight')]
    apply(kind,data,model)

if __name__=='__main__':main(sys.argv[1])
