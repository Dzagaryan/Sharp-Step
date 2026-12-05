from experiment import *
from collections import defaultdict
from scipy.stats import t as dist
def interval(d):
    d=np.array(d);mu=np.mean(d);hw=dist.ppf(.975,len(d)-1)*np.std(d,ddof=1)/np.sqrt(len(d))
    return dict(mean=mu,lo=mu-hw,hi=mu+hw,positive=int(np.sum(d>1e-10)),n=len(d))
def rows_in(split,n):
    files=sorted((HERE/split).glob('*.json'));assert len(files)==n,(split,len(files),n)
    for f in files:yield read(f)
def controller_summary(split):
    n=27 if split=='dev' else 108;fam=defaultdict(list);cost=defaultdict(list);drops=defaultdict(list);frames=[]
    keys=('rms','fov','offset','visible')
    for r in rows_in('live-'+split,n):
        for v in r['rows']:
            lbl=v['label'];dt=v['depth']
            for f in v['frames']:
                frames.append(dict(family=r['family'],branch=r['branch'],depth=dt,label=lbl,**f))
                if f['frame']>=0:fam[dt,lbl,r['family']].append([f[k] for k in keys])
            cost[dt,lbl]+=v['ms'];drops[dt,lbl]+=v['miss']
    savecsv(HERE/('live-'+split+'-frames.csv'),frames)
    grouped=defaultdict(list)
    for (d,lbl,f),vs in sorted(fam.items()):grouped[d,lbl].append(np.mean(vs,axis=0))
    table=[];effects=[]
    for (d,lbl),vs in sorted(grouped.items()):
        arr=np.array(vs);cc=cost[d,lbl];dr=drops[d,lbl]
        table.append(dict(depth=d,label=lbl,**dict(zip(keys,arr.mean(0))),latency50=np.median(cc),latency95=np.percentile(cc,95),latency99=np.percentile(cc,99),
                         late_n=sum(dr),packets=len(cc),on_time_pct=100*(1-np.mean(dr))))
        base='common_base' if lbl=='common_plan' else 'idealclock_base' if lbl=='idealclock_plan' else 'mean'
        effects.append(dict(depth=d,label=lbl,base=base,**interval(np.array(grouped[d,base])[:,0]-arr[:,0])))
    savecsv(HERE/('live-'+split+'-table.csv'),table);savecsv(HERE/('live-'+split+'-effects.csv'),effects)
    return {(r['depth'],r['label']):r for r in table}
def image_summary(split):
    n=27 if split=='dev' else 108;fams=defaultdict(list);allrows=[]
    for r in rows_in('rgb-'+split,n):
        for v in r['rows']:
            fams[v['area'],v['label'],r['family']].append([v[k] for k in ('clean','expected','noisy','valid')]);allrows.append(dict(family=r['family'],clip=r['clip'],**v))
    groups=defaultdict(list)
    for (a,l,f),vs in sorted(fams.items()):groups[a,l].append(np.nanmean(np.array(vs,dtype=float),axis=0))
    absrows=[];effects=[]
    for (a,l),vals in sorted(groups.items()):
        arr=np.array(vals);base=np.array(groups[a,'mean'])
        for i,k in enumerate(('clean','expected','noisy','valid')):
            effects.append(dict(area=a,label=l,metric=k,**interval(arr[:,i]-base[:,i])))
        absrows.append(dict(area=a,label=l,**dict(zip(('clean','expected','noisy','valid'),arr.mean(0)))))
    savecsv(HERE/('rgb-'+split+'-frames.csv'),allrows);savecsv(HERE/('rgb-'+split+'-table.csv'),absrows);savecsv(HERE/('rgb-'+split+'-effects.csv'),effects)
    return {(rr['area'],rr['label']):rr for rr in absrows}
if __name__=='__main__':
    split=sys.argv[1];b=controller_summary(split)
    if len(sys.argv)>2:
        imgs=image_summary(split)
        if split=='dev':
            gain=b[1.,'mean']['rms']-b[1.,'correct']['rms'];common=b[1.,'common_base']['rms']-b[1.,'common_plan']['rms']
            keep=gain>=.01 and common>=.01 and b[1.,'correct']['fov']>=b[1.,'mean']['fov']-.02 and b[1.,'correct']['on_time_pct']>=95
            write(HERE/'live-gate.json',{'pass':bool(keep),'gain':gain,'common':common,'deadline_pct':b[1.,'correct']['on_time_pct'],
                                         'rgb_target_expected_db':imgs['target','correct']['expected']-imgs['target','mean']['expected']})
