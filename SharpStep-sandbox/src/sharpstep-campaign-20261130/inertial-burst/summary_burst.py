from experiment_burst import *
from live_summary import interval
def table(split):
    files=sorted((HERE/split).glob('*.json'));assert len(files)==(27 if split=='dev' else 108)
    fam=defaultdict(list);lat=defaultdict(list)
    for f in files:
        r=read(f)
        for v in r['rows']:
            k=(v['dose'],v['label'],v['denoise']);fam[k,r['family']].append([v[h] for h in ('full','target','common','any')])
            lat[k].append(v['latency_ms'])
    groups=defaultdict(list)
    for (k,f),v in sorted(fam.items()):groups[k].append(np.nanmean(np.array(v,dtype=float),axis=0))
    rows={}
    for k,data in groups.items():
        avg=np.mean(data,axis=0);ts=lat[k]
        rows[k]=dict(dose=k[0],label=k[1],denoise=k[2],full=avg[0],target=avg[1],four=avg[2],any=avg[3],ms50=np.median(ts),ms95=np.percentile(ts,95),ms99=np.percentile(ts,99))
    savecsv(HERE/(split+'-all.csv'),list(rows.values()))
    if split=='dev':
        best={};den={}
        for dose in (40,200,1000):
            den[str(dose)]={}
            for method in METHODS:
                dn=max(DENOISE,key=lambda d:rows[dose,method,d]['full'])
                best[dose,method]=rows[dose,method,dn];den[str(dose)][method]=dn
        visual=['fast','medium','ecc'];inertial=['imu','imu-fast','imu-medium','imu-ecc']
        eligible=lambda m:best[200,m]['ms95']<=13.33
        v=max([m for m in visual if eligible(m)] or visual,key=lambda m:best[200,m]['full'])
        cm=max([m for m in inertial if eligible(m)] or inertial,key=lambda m:best[200,m]['full'])
        gain=best[200,cm]['full']-best[200,'single']['full']
        passed=gain>=.2 and best[200,cm]['ms95']<=13.33
        write(HERE/'gate.json',{'pass':bool(passed),'visual':v,'combined':cm,'denoise':den,'full_gain':gain,'ms95':best[200,cm]['ms95']})
    p=read(HERE/'gate.json');selected=[];contrasts=[]
    for (dose,m,dn),row in rows.items():
        if p['denoise'][str(dose)][m]!=dn:continue
        selected.append(row)
        for base in ('single',p['visual'],'stack','imu'):
            comp=p['denoise'][str(dose)][base];d=np.array(groups[dose,m,dn])-np.array(groups[dose,base,comp])
            for i,metric in enumerate(('full','target')):contrasts.append(dict(dose=dose,label=m,base=base,metric=metric,**interval(d[:,i])))
    savecsv(HERE/(split+'-table.csv'),selected);savecsv(HERE/(split+'-effects.csv'),contrasts)
if __name__=='__main__':table(sys.argv[1])
