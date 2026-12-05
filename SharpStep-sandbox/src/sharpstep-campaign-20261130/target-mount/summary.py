from experiment import *
from scipy.stats import t as dist
from collections import defaultdict
def summarize(split):
    files=sorted((HERE/split).glob('*.json'));assert len(files)==(27 if split=='dev' else 108)
    frames=[];cost=defaultdict(list);vals=defaultdict(list);keys=['rms','fov','offset','visible']
    for f in files:
        r=read(f)
        for z in r['rows']:
            for fr in z['frames']:
                frames.append(dict(family=r['family'],branch=r['branch'],depth=z['depth'],label=z['label'],**fr))
                if fr['frame']>=0:vals[z['depth'],z['label'],r['family']].append([fr[k] for k in keys])
            cost[z['depth'],z['label']].append(dict(ms=z['ms'],ok=sum(v for k,v in z['stats'].items() if k.startswith('solved')),n=sum(z['stats'].values()),vmax=z['max_speed'],amax=z['max_acc'],angle=z['max_angle']))
    savecsv(HERE/(split+'-frames.csv'),frames)
    costs=[]
    for (depth,lbl),cc in sorted(cost.items()):
        ts=sum([c['ms'] for c in cc],[])
        costs.append(dict(depth=depth,label=lbl,ms_p95=np.percentile(ts,95) if ts else 0,ms_median=np.median(ts) if ts else 0,
            **{k:sum(c[k] for c in cc) for k in ('ok','n')},**{k:max(c[k] for c in cc) for k in ('vmax','amax','angle')}))
    savecsv(HERE/(split+'-cost.csv'),costs)
    fam=defaultdict(list);s={}
    for (dt,lbl,f),vs in sorted(vals.items()):fam[dt,lbl].append(np.mean(vs,axis=0))
    for k,v in fam.items():s[k]=dict(zip(keys,np.mean(v,axis=0)))
    savecsv(HERE/(split+'-means.csv'),[dict(depth=k[0],label=k[1],**v) for k,v in s.items()])
    if split=='dev':
        best=min(['gyro','mean','curve'],key=lambda x:s[1.,x]['rms'])
        cs=[]
        for m in ['mean','curve']:
            for w in [.25,.5,1.]:
                cand=m+str(w);g=s[1.,best]['rms']-s[1.,cand]['rms'];cs.append((g,m,w,cand))
        g,m,w,nam=max(cs)
        keep=g>=.01 and s[1.,m]['rms']-s[1.,nam]['rms']>=.01 and s[1.,nam]['fov']>=s[1.,best]['fov']-.02
        write(HERE/'gate.json',{'pass':bool(keep),'base':best,'mode':m,'gain':w,'candidate':nam,'gain_px':g})
    ga=read(HERE/'gate.json');b=ga['base'];out=[]
    for (depth,lbl),vs in sorted(fam.items()):
        d=np.array(fam[depth,b])[:,0]-np.array(vs)[:,0];mean=d.mean();half=dist.ppf(.975,len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
        out.append(dict(depth=depth,label=lbl,base=b,gain=mean,lo=mean-half,hi=mean+half,positive=int((d>1e-10).sum()),n=len(d)))
    savecsv(HERE/(split+'-contrasts.csv'),out)
if __name__=='__main__':summarize(sys.argv[1])
