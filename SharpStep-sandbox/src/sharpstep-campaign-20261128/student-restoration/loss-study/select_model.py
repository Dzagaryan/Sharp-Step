"""Apply preregistered first-seed max-min ranking on old VAL; efficacy of the second seed is descriptive."""
import math
from pathlib import Path
import sys
import numpy as np
import torch
HERE=Path(__file__).resolve().parent;BASE=HERE.parent
sys.path.insert(0,str(BASE))
from shared import AREA,IDS,SEEDS,MODES,save,read,routes,digest
from inference import restore,load

def loss_metrics(im,ref):
    d=np.square(im.astype('f8')-ref)
    return dict(mse=float(d.mean()),psnr=float(-10*np.log10(d.mean()/255**2)))
def aggregate(vals):
    return dict(frame_db=float(np.mean([x['psnr'] for x in vals])),
                pooled_db=float(-10*np.log10(np.mean([x['mse'] for x in vals])/255**2)))
def ci(v):
    from scipy.stats import t
    a=np.asarray(v);m=a.mean();hw=t.ppf(.975,len(a)-1)*a.std(ddof=1)/np.sqrt(len(a))
    return dict(mean=float(m),ci=[float(m-hw),float(m+hw)],by_route=a.tolist())
@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    models={f'equal-{s}-{m}':load(HERE/'equal/models'/f'{s}-{m}.pt') for s in SEEDS for m in MODES}
    all_routes={};theframes=HERE/'val';theframes.mkdir(exist_ok=True)
    for k in routes('validation'):
        with np.load(AREA/'frames'/f'{k}.npz') as z,np.load(BASE/'cache'/f'{k}.npz') as c:
            imgs,refs,g=z['noisy'],z['sharp'],c['gyro']
        base=read(BASE/'val-frames'/f'{k}.json');rows=[]
        for j in range(len(IDS)):
            old=base[j]['methods'];metrics={f'balanced-{s}-{m}':old[f'{s}-{m}'] for s in SEEDS for m in MODES}
            metrics.update(teacher=old['teacher'],first_blind=old['first_blind'],photon=old['photon'])
            for name,net in models.items():
                metrics[name]=loss_metrics(restore(net,imgs[j],None if name.endswith('rgb') else g[j]),refs[j])
            rows.append(dict(i=int(IDS[j]),metrics=metrics))
        save(theframes/f'{k}.json',rows)
        all_routes[k]={m:aggregate([r['metrics'][m] for r in rows]) for m in rows[0]['metrics']}
    mean={m:{q:float(np.mean([r[m][q] for r in all_routes.values()])) for q in ('frame_db','pooled_db')}
          for m in next(iter(all_routes.values()))}
    table=[]
    for weight in ('balanced','equal'):
        for mode in ('gyro','distilled'):
            name=f'{weight}-71103-{mode}'
            df=mean[name]['frame_db']-mean['teacher']['frame_db'];dp=mean[name]['pooled_db']-mean['teacher']['pooled_db']
            db=mean[name]['frame_db']-mean['first_blind']['frame_db']
            table.append(dict(name=name,weighting=weight,mode=mode,frame_delta_teacher=df,pooled_delta_teacher=dp,
                    frame_delta_first_blind=db,eligible=db>.20,score=min(df,dp)))
    valid=[r for r in table if r['eligible']] or table
    high=max(r['score'] for r in valid)
    tied=[r for r in valid if abs(r['score']-high)<=1e-12]
    winner=min(tied,key=lambda r:(r['mode']!='gyro',r['weighting']!='balanced'))
    winner_path=(BASE if winner['weighting']=='balanced' else HERE/'equal')/'models'/f"71103-{winner['mode']}.pt"
    matched_mode='rgb' if winner['mode']=='gyro' else 'rgb-distilled'
    if matched_mode=='rgb-distilled':control=HERE/winner['weighting']/'models'/f'71103-{matched_mode}.pt'
    else:control=(BASE if winner['weighting']=='balanced' else HERE/'equal')/'models'/'71103-rgb.pt'
    comparisons={}
    for s in SEEDS:
        for m in MODES:
            n=f'equal-{s}-{m}';o=f'balanced-{s}-{m}'
            comparisons[n+'_minus_balanced']={q:ci([r[n][q]-r[o][q] for r in all_routes.values()]) for q in ('frame_db','pooled_db')}
    for baseline in ('teacher','first_blind',f"{winner['weighting']}-71103-rgb"):
        comparisons['winner_minus_'+baseline]={q:ci([r[winner['name']][q]-r[baseline][q] for r in all_routes.values()]) for q in ('frame_db','pooled_db')}
    save(HERE/'selection.json',dict(winner=winner,table=table,mean=mean,by_route=all_routes,contrasts=comparisons,
         checkpoint=str(winner_path.relative_to(BASE)),sha256=digest(winner_path),
         rgb_control=str(control.relative_to(BASE)),requires_matched_distilled=matched_mode=='rgb-distilled',
         engineering_only=not any(r['eligible'] for r in table)))
    print(winner,control,flush=True)
if __name__=='__main__':main()
