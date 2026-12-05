"""Reconstruct the physical sink choice from ACK timestamps, payload CRC, and saved bytes."""
import sys,os,csv,json,zlib,time
from pathlib import Path
import numpy as np,cv2
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from analysis import ci,ratio_ci,SRC
import evaluate_bank as ev
A=('base','base_refit','detail_planes','rgb')
D=(50,200,1000)
def metric(rgb,gt,truth,n):
    q=ev.photo_metrics(rgb,gt)['rgb'];t=ev.previous.measure_trajectories([cv2.cvtColor(a,cv2.COLOR_RGB2GRAY) for a in rgb],truth,n)['gaussian']['all']
    return np.array([q['db'][0],q['mse'][0],t['epe'],t['ret']])
def calc(profile):
    arms=('base_refit','rgb') if profile=='4prep' else A
    obs=HERE/f'observed-{profile}';state={};timed={};totals={}
    for arm in arms:
        raw=[]
        for i in range(3):
            with (HERE/'clocks'/f'val-{arm}-{profile}-b{i}.csv').open() as f:raw.extend(csv.DictReader(f))
        ga={}
        for r in raw:ga.setdefault((r['key'],int(r['start']),int(r['l'])),[]).append(r)
        assert len(raw)==1080 and len(ga)==90
        for l in D:
            rr=[r for r in raw if int(r['l'])==l]
            timed.setdefault(l,{})[arm]=dict(n=len(rr),late_full=sum(float(v['final_ms'])>100/3 for v in rr),none=sum(v['chosen']=='none' for v in rr),base_only=sum(v['chosen']=='base' and arm=='rgb' for v in rr),sourcetick_full=sum(float(v['final_due_ms'])<=100/3 for v in rr),stage_ms={k:np.quantile([float(r[k]) for r in rr],[.5,.95,.99]).tolist() for k in ('first_ms','final_ms','queue_ms','jitter_ms','final_due_ms')},full_20=sum(float(v['final_ms'])<=20 for v in rr))
        for (key,st,l),rr in ga.items():
            va=state.setdefault((key,st,l),{})
            with np.load(SRC/'images'/key/f'{st}.npz') as ff:gt=ff['sharp'][-12:];truth=ff['truth'];n=int(ff['n_all'])
            with np.load(HERE/'references'/key/f'{st}-{l}.npz') as ref:
                names=(('base','rgb') if arm=='rgb' else (arm,));v={}
                for name in names:
                    v[name]=np.load(obs/arm/key/f'{st}-{l}-{name}.npy')
                    d=np.abs(v[name].astype('i2')-ref[name].astype('i2'))
                    res=totals.setdefault((arm,name),dict(n=0,different=0,over_one=0,max=0));res['n']+=int(d.size);res['different']+=int((d!=0).sum());res['over_one']+=int((d>1).sum());res['max']=max(res['max'],int(d.max()))
                expect=metric(ref[arm],gt,truth,n);full=metric(v[arm],gt,truth,n)
                values={'full': full,'reference':expect}
                for budget in (20,100/3):
                    seen=np.zeros_like(v[arm][0]);seq=[]
                    for j,r in enumerate(rr):
                        assert j==int(r['j']) and zlib.crc32(v[arm][j])==int(r['final_crc'])
                        if arm=='rgb':assert zlib.crc32(v['base'][j])==int(r['first_crc'])
                        selected=arm if float(r['final_ms'])<=budget else 'base' if arm=='rgb' and float(r['first_ms'])<=budget else 'none'
                        if budget>30:assert selected==r['chosen']
                        if selected!='none':seen=v[selected][j]
                        seq.append(seen)
                    values[str(round(budget))]=metric(np.stack(seq),gt,truth,n)
                va[arm]=values
    by={};con={}
    for l in D:
        routes=sorted({k[0] for k in state})
        vals={key:{m:{k:np.mean([state[key,st,l][m][k] for st in (38,98)],axis=0).tolist() for k in ('full','reference','33','20')} for m in arms} for key in routes}
        by[l]=vals;con[l]={}
        for budget in ('full','33','20','reference'):
            for ref in (v for v in ('base','base_refit','detail_planes') if v in arms):
                a=np.array([vals[k]['rgb'][budget] for k in routes]);b=np.array([vals[k][ref][budget] for k in routes])
                con[l][f'{budget}-rgb-vs-{ref}']={k:ci(v) for k,v in zip(('db','epe','ret'),[(a-b)[:,0],(b-a)[:,2],(a-b)[:,3]])};con[l][f'{budget}-rgb-vs-{ref}']['pooled_db']=ratio_ci(a[:,1],b[:,1])
        for arm in arms:
            err=np.array([np.array(vals[k][arm]['full'])-vals[k][arm]['reference'] for k in routes])
            con[l][arm+'_error_mean']=err.mean(0).tolist()
    t={a+'/'+b:v for (a,b),v in totals.items()}
    for v in t.values():v['fraction_different']=v['different']/v['n']
    f=HERE/f'outcomes-{profile}.json';f.write_text(json.dumps(dict(profile=profile,coverage=timed,fidelity=t,contrasts=con,values_by_world=by,metric_order=['mean_frame_psnr_db','pooled_mse_codes2','gaussian_epe_px192','gaussian_retention_percent']),indent=1)+'\n');print(profile,'done',flush=True)
if __name__=='__main__':
    cpu=int(os.environ.get('METRIC_CPU','7'))
    if sys.argv[1]=='4prep':cpu=30
    if sys.argv[1]=='6emt':
        while not (HERE/'clocks/val-rgb-adaptive-3p-b2.json').exists():time.sleep(2)
        cpu=7
    os.sched_setaffinity(0,{cpu});cv2.setNumThreads(1);calc(sys.argv[1])
