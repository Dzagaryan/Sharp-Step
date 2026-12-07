"""Frozen selection, two causal predictions on identical frames for every clock condition."""
import itertools,json,os,sys
from pathlib import Path
import numpy as np,torch
from camera import ROOT,TAU,times,subset,relpose,group_masks,GROUPS
from signals import route,observation,available_counts,PERIODS,CMD_PERIODS
from fit import DEVICE,restore
from evaluate import paired
from metrics import mse
def grid():
    for exp,imu,cmd,phase_index in itertools.product((10,20,30,40),PERIODS,CMD_PERIODS,(0,1)):
        phase=0 if not phase_index else max(1,imu//2)
        yield dict(exp=exp,imu=imu,cmd=cmd,enc=20,foot=10,phase=phase,tag='grid')
    for exp,pair in itertools.product((10,20,30,40),((50,10),(20,50),(50,50))):
        for phase in (0,2):
            yield dict(exp=exp,imu=5,cmd=0,enc=pair[0],foot=pair[1],phase=phase,tag='thinned')
    # Jointly sparse clocks give 10-40ms windows with zero new deliveries from every sensor.
    for exp,imu,cmd,phase_index in itertools.product((10,20,30,40),(40,50),(0,20,50),(0,1)):
        yield dict(exp=exp,imu=imu,cmd=cmd,enc=50,foot=50,phase=phase_index*(imu//2),tag='all-sparse')
def run():
    target=ROOT/'rates';target.mkdir(exist_ok=True)
    sel=json.loads((ROOT/'selection.json').read_text());names=sel['top3'];models=[restore(n) for n in names]
    rows=[r for r in json.loads((ROOT/'routes.json').read_text()) if r['split']=='test']
    per={}
    for exp in (10,20,30,40):
        ids=[];groups=[];gold=[];loc=[]
        for r in rows:
            c=times(r);cs=c[(c>=1350)&(c<=6750)&subset(r,c)]
            obs,*_=route(r['key']);groups.extend(group_masks(obs,cs,exp,r));gold.extend(relpose(obs,cs,TAU*exp))
            ids.extend([(r['key'],int(t)) for t in cs]);loc.append(cs)
        per[exp]=(np.array(gold),loc)
        np.savez_compressed(target/f'ids-{exp}.npz',route=[k for k,t in ids],center=[t for k,t in ids],groups=np.array(groups))
    specs=list(grid());(target/'grid.json').write_text(json.dumps(specs,indent=1))
    for j,s in enumerate(specs):
        dest=target/f'{j:03}.npz'
        if dest.exists():continue
        exp=s['exp'];prof=(s['imu'],s['cmd'],s['enc'],s['foot'],s['phase'])
        truth,loc=per[exp];xx=[[] for _ in range(7)];nn=[]
        for r,cs in zip(rows,loc):
            for coll,x in zip(xx,observation(r,cs,exp,-1,prof)):coll.append(x)
            nn.append(available_counts(r,cs,exp,prof))
        xx=[torch.from_numpy(np.concatenate(z)).to(DEVICE) for z in xx]
        values=[];poses=[]
        for m in models:
            result=paired(m,xx);poses.append(result)
            values.append([mse(v,truth) for v in result])
        with dest.with_suffix('.partial').open('wb') as f:
            np.savez_compressed(f,models=names,mse=np.array(values,'f4'),pose=np.array(poses,'f4'),counts=np.vstack(nn))
        dest.with_suffix('.partial').replace(dest)
        if j%12==0:print(j+1,len(specs),flush=True)
if __name__=='__main__':run()
