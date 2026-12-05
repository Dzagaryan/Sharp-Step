"""External development check on fixed-eight camera data, held-out physical phases +5 and +10ms."""
from pathlib import Path
import numpy as np
from budget import H,read,save,choose
src=H.parent/'four-stage-fixed-phase-live-v1'
rows=[]
for base in sorted((src/'scores').glob('*-p00.json')):
    state=read(base);name=state['start']
    case=src/'cases'/f'{name}-p00-B-mid'
    e=read(case/'events.json');fs=e['frames']
    w=np.load(case/'wall-clock.npz');ep=float(w['epoch']);phy=w['time_s'];h=w['host_s']-ep
    a=e['acts'];poll=np.array([r['poll_host']-ep for r in a]);act=np.array([r['applied_host']-ep for r in a])
    centers=np.array([r['center_s'] for r in fs]);latest=np.array([r['last_row_end_s'] for r in fs])
    rdy=np.array([r['ready_host']-ep for r in fs]);ids=np.arange(6,66)
    for ph in (0,5,10):
        shift=.001*ph;src0=np.searchsorted(phy,latest-1e-10);new=np.searchsorted(phy,latest+shift-1e-10)
        pred,chosen=choose(rdy+h[new]-h[src0],poll,act,centers+shift)
        actual=read(src/'scores'/f'{name}-p{ph:02d}.json')['cases']['B-mid']['frames']
        y=[actual[str(i)]['applied_ms'] is not None and actual[str(i)]['applied_ms']<=1000/30 for i in ids]
        yp=(pred[ids]<=1/30+1e-10)
        rows.append(dict(start=name,phase=ph,predicted=int(yp.sum()),observed=sum(y),frame_classification_match=int(np.sum(yp==y)),n=60))
save('fixed-phase-check.json',rows)
for ph in (0,5,10):
    rr=[r for r in rows if r['phase']==ph];print(ph,sum(r['predicted'] for r in rr),sum(r['observed'] for r in rr),sum(r['frame_classification_match'] for r in rr))
