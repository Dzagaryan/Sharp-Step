"""Family-paired inference and unconditional per-frame deadline statistics."""
from pathlib import Path
from collections import defaultdict
import csv,json,sys
import numpy as np
D=Path(__file__).resolve().parent
MODES=['mhc','base','full','dual']
ARMS=['visible','own_db','buf_db','own_end_epe','buf_end_epe','own_ret','buf_ret','fresh',
      'never_first','used_any_rgb','own_mean_epe','buf_mean_epe','timely_correct','delta_native_rms_rad']
def stats(v):
    a=np.asarray(v,float);b=np.sort(a);r=[b[max(0,int(np.ceil(q*len(b)))-1)] for q in [.50,.95,.99]]
    return [float(x) if np.isfinite(x) else None for x in r]
def aggr(mode,key,cases):
    metric=[];ages=[];allage=[];tick_jitter=[];physical=[];sensor=[];source=[];opt=[];track=[];wire=[];aged_sensor=[]
    for z in cases:
        frames=z['frames'];logs=z['logs'];motor=z['motor'];stamps=z['stamps']
        for f in frames:
            ages.append(f['age'] if f['age'] is not None else np.inf)
            if f['age'] is not None:allage.append(f['age'])
            physical.append(f['ideal_age'])
        tick_jitter.extend([(v['recv']-v['nominal'])*1e-6 for v in motor]);wire.extend([(v['recv']-v['wrote'])*1e-6 for v in motor])
        aged_sensor.extend([(v['nominal']-v['feature_recv'])*1e-6 for v in motor if v.get('feature_recv') is not None])
        main=int(mode in ('dual','full'));primary=[v for v in logs if v['slot']==main]
        sensor.extend([(v['read']-stamps[v['i']]['due'])*1e-6 for v in primary]);source.extend([(v['entered']-v['due'])*1e-6 for v in stamps])
        opt.extend([(v['rgb']-v['read'])*1e-6 for v in primary]);track.extend([(v['feature']-v['rgb'])*1e-6 for v in primary])
        metric.append(dict(visible=np.mean([v['visible'] for v in frames]),own_db=np.mean([v['own_db'] for v in frames]),buf_db=np.mean([v['buf_db'] for v in frames]),
            own_end_epe=frames[-1]['own_epe'],buf_end_epe=frames[-1]['buf_epe'],own_ret=float(all(v['own_ret'] for v in frames)),
            buf_ret=float(all(v['buf_ret'] for v in frames)),fresh=np.mean([v['fresh'] for v in frames]),never_first=np.mean([v['age'] is None for v in frames]),
            used_any_rgb=np.mean([v['buf_fid']>=0 for v in frames]),own_mean_epe=np.mean([v['own_epe'] for v in frames]),
            buf_mean_epe=np.mean([v['buf_epe'] for v in frames]),timely_correct=np.mean([v['fresh'] and v['own_ret'] for v in frames]),
            delta_native_rms_rad=np.mean([r['delta_native_rms_rad'] for r in motor if r['fid']>=0]) if any(r['fid']>=0 for r in motor) else 0.))
    return {k:np.mean([r[k] for r in metric]) for k in ARMS},[ages,allage,tick_jitter,physical,sensor,source,opt,track,wire,aged_sensor]
def analyze(src='strict'):
    files=sorted((D/src).glob('*/*.json'));assert len(files)==384,(src,len(files))
    archive=[json.loads(p.read_text()) for p in files]
    if src=='strict':
        for z in archive:
            for r in z['motor']:
                assert r['feature_recv'] is None or r['feature_recv']<=r['nominal']
            for f in z['frames']:
                assert not f['fresh'] or f['ideal_age']<=1000/30+1e-5
    grouped=defaultdict(list);cross=defaultdict(list)
    for z in archive:
        key,start,l,ms,adc,mode=z['job'];grouped[l,adc,mode,key].append(z);cross[key,start,l].append(z)
    checked=0;bad=0;raw_counts=0
    for names,records in cross.items():
        assert len({str(z['point']) for z in records})==1
        for arm in MODES:
            zz=[v for v in records if v['job'][-1]==arm];assert len(zz)==2
            eq=lambda r:[(i['i'],i['slot'],i['raw_crc'],i['crc'],i['ok'],i['xy']) for i in r['logs']]
            assert eq(zz[0])==eq(zz[1]),(names,arm)
        for tag,i in [('base',0),('full',1)]:
            main=next(z for z in records if z['job'][-1]==tag)
            dual=next(z for z in records if z['job'][-1]=='dual')
            left=[(r['crc'],r['xy'],r['ok']) for r in main['logs']]
            right=[(r['crc'],r['xy'],r['ok']) for r in dual['logs'] if r['slot']==i]
            checked+=len(left);bad+=sum(a!=b for a,b in zip(left,right));raw_counts+=len(left)
    assert bad==0,(checked,bad)
    rows=[];effects={};idx=np.random.default_rng(7639281).integers(12,size=(20000,12))
    for l in (50,1000):
        for adc in (2,14):
            fam={};tim={}
            for mode in MODES:
                records=[aggr(mode,None,sorted(grouped[l,adc,mode,f'{k:04d}'],key=lambda z:z['job'][1])) for k in range(1,46,4)]
                fam[mode]=np.array([[v[0][m] for m in ARMS] for v in records])
                vals=list(zip(*(v[1] for v in records)));vs=[sum(v,[]) for v in vals]
                names=['age','conditional','tick','ideal','raw_transport','source_jitter','optics','track','wire','sensor_age_at_tick']
                timing={n:stats(v) if v else [None,None,None] for n,v in zip(names,vs)}
                tim[mode]=timing['age'][1]
                row=dict(light=l,readout=adc,mode=mode,n=len(vs[0]),**dict(zip(ARMS,np.mean(fam[mode],axis=0))))
                for n,val in timing.items():
                    for p,v in zip((50,95,99),val):row[f'{n}_p{p}']=v
                rows.append(row)
            c={}
            for path,ref in [('full','base'),('full','mhc'),('dual','base'),('dual','mhc'),('base','mhc')]:
                d=fam[path]-fam[ref]
                eff={m:dict(mean=x,lo=lo,hi=hi) for m,x,(lo,hi) in zip(ARMS,d.mean(0),np.quantile(d[idx].mean(1),[.025,.975],axis=0).T)}
                eff['p95_ms_faster']=None if tim[path] is None or tim[ref] is None else tim[ref]-tim[path]
                c[path+'-'+ref]=eff
            effects[f'{l}/{adc}']=c
    d=D/(src+'-table.csv')
    with d.open('w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    out=dict(confirmed_cases=len(archive),images=sum(len(z['frames']) for z in archive),motor_received=sum(len(z['motor']) for z in archive),
             moved_ticks=sum(r['delta_native_rms_rad']>1e-6 for z in archive for r in z['motor']),
             revised_color_and_track_parity=dict(total=checked,fail=bad),groups=rows,effects=effects)
    (D/(src+'-report.json')).write_text(json.dumps(out,indent=1,allow_nan=False)+'\n')
if __name__=='__main__':analyze(sys.argv[1] if len(sys.argv)>1 else 'strict')
