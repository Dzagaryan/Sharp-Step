from check import *
from live_summary import interval
def report(split):
    files=sorted((D/split).glob('*.json'));assert len(files)==(108 if split=='opened' else 72)
    stage=defaultdict(list);observed=defaultdict(list);wait=defaultdict(list);ages=defaultdict(list);counts=defaultdict(lambda:np.zeros(2,dtype=int));rows=[]
    for f in files:
        r=read(f)
        for z in r['rows']:
            k=(int(z['ideal']),z['method']);used=[v for v in z['frames'] if v['frame']>=0]
            vals=[np.mean([f[a] for f in used]) for a in ('rms','fov','offset','visible')]
            for area in ('target','full'):
                cells=[f for f in z['images'] if f['area']==area and f['expected'] is not None]
                vals.extend([np.mean([f[a] for f in cells]) if cells else np.nan for a in ('expected','noisy')])
            stage[k,r['family']].append(vals);observed[k]+=z['detections'];wait[k]+=[t for t in z['ms'] if t is not None]
            counts[k]+=np.array([sum(z['eligible']),sum(z['miss'])]);ages[k]+=[t for t in z['age'] if t is not None];rows.append(dict(family=r['family'],clip=r['clip'],ideal=k[0],label=k[1],**dict(zip(('rms','fov','offset','vis','target','target_noisy','full','full_noisy'),vals))))
    groups=defaultdict(list)
    for (k,f),vs in sorted(stage.items()):groups[k].append(np.nanmean(np.array(vs),axis=0))
    table={};fx=[]
    for (ideal,lbl),vs in sorted(groups.items()):
        a=np.array(vs);obs=observed[ideal,lbl];good=[d for d in obs if d['accepted']];err=np.array([v['error'] for v in good]);cc=counts[ideal,lbl];n=len(files)*6
        row=dict(ideal=ideal,label=lbl,**dict(zip(('rms','fov','offset','vis','target','target_noisy','full','full_noisy'),a.mean(0))),
            eligible=int(cc[0]),timely=int(cc[0]-cc[1]),assigned=n,detect_n=len(obs),accepted=len(good),seen=sum(v['seen'] for v in obs),
            bad3=int((err>3).sum()),bad10=int((err>10).sum()),false_outside=sum(not v['seen'] for v in good),
            median_err=np.median(err),p95_err=np.percentile(err,95),p95_det_ms=np.percentile([v['ms'] for v in obs],95),p95_ctrl_ms=np.percentile(wait[ideal,lbl],95),
            median_age_ms=np.median(ages[ideal,lbl]))
        table[ideal,lbl]=row
        for i,k in enumerate(('rms','fov','offset','vis','target','target_noisy','full','full_noisy')):
            d=a[:,i]-np.array(groups[ideal,'base'])[:,i];fx.append(dict(ideal=ideal,label=lbl,metric=k,**interval(-d if k=='rms' else d)))
    savecsv(D/(split+'-table.csv'),list(table.values()));savecsv(D/(split+'-effects.csv'),fx);savecsv(D/(split+'-routes.csv'),rows)
    if split=='opened':
        a=table[0,'base'];b=table[0,'plan'];write(D/'opened.json',{'gate':bool(b['eligible']/b['assigned']>=.9 and a['rms']-b['rms']>=.01 and b['target']>a['target']),
            'eligible':b['eligible']/b['assigned'],'gain':a['rms']-b['rms'],'target':b['target']-a['target']})
if __name__=='__main__':report(sys.argv[1])
