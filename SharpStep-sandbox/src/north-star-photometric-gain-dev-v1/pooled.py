"""Retain even fully white/black identical frames by pooling route MSE before taking its logarithm."""
import argparse,json
from pathlib import Path
import numpy as np
from summarize import HERE,read,loc,iv
def run(root):
    ds=[read(p) for p in sorted((root/'scores').glob('*.json'))];assert len(ds)==8
    result={}
    for cut in ['all','dark','bright','first7']:
        states={};unit={};inf={}
        for d in ds:
            _,ids=loc(d,cut);modes=d['photo'];p='-'.join(d['row']);unit[p]={}
            for mode,records in modes.items():
                db=np.array(records,dtype='f8')[ids];isinf=np.isnan(db);r=255**2*10**(-np.nan_to_num(db,nan=np.inf)/10)
                assert (r[isinf]==0).all()
                m=r.mean(axis=0);assert (m>0).all(),(cut,p,mode)
                unit[p][mode]=(10*np.log10(255**2/m)).tolist()
                inf.setdefault(mode,np.zeros(4,int));inf[mode]+=isinf.sum(axis=0)
        for id in sorted({v['row'][0] for v in ds}):
            rr=[v for k,v in unit.items() if k.startswith(id+'-')];assert len(rr)==2
            states[id]={k:np.mean([z[k] for z in rr],axis=0).tolist() for k in modes}
        ab={m:[iv([r[m][i] for r in states.values()]) for i in range(4)] for m in modes}
        pairs=[]
        for dev in ('ideal','fixed','auto'):
            for post in ('raw','Photon')+(() if dev=='ideal' else ('known',)):pairs.append((f'{dev}-L/{post}',f'{dev}-F8/{post}'))
        dif={f'{a} vs {b}':[iv([v[a][i]-v[b][i] for v in states.values()]) for i in range(4)] for a,b in pairs}
        result[cut]=dict(metric_order=['scene_full','scene_crop','command_full','command_crop'],coverage=sum(len(loc(d,cut)[1]) for d in ds),abs=ab,diff=dif,plus_infinity_frame_counts={k:v.tolist() for k,v in inf.items()},individual=unit)
    (root/'inclusive-psnr.json').write_text(json.dumps(result,allow_nan=False,separators=(',',':'))+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=HERE);a=p.parse_args();run(a.out)
