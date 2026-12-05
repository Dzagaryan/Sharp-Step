from replay import *
from live_summary import interval
from collections import defaultdict
def values(split,kind):
    src=D/split/kind;out=[read(p) for p in sorted(src.glob('*.json'))];assert len(out)==(108 if split=='opened' else 72)
    return out
def report(split):
    group=defaultdict(list);lat=defaultdict(list);miss=defaultdict(list);allframes=[]
    for r in values(split,'out'):
        for z in r['rows']:
            k=(z['depth'],z['load'],z['label']);lat[k]+=z['ms'];miss[k]+=z['miss']
            for f in z['frames']:
                allframes.append(dict(family=r['family'],branch=r['branch'],depth=k[0],load=k[1],label=k[2],**f))
                if f['frame']>=0:group[k,r['family']].append([f[q] for q in ('rms','fov','offset','visible')])
    savecsv(D/split/'frames.csv',allframes)
    grouped=defaultdict(list)
    for (k,f),vs in sorted(group.items()):grouped[k].append(np.mean(vs,axis=0))
    table={};fx=[]
    for (d,l,a),vs in sorted(grouped.items()):
        arr=np.array(vs);cc=lat[d,l,a];dr=miss[d,l,a]
        table[d,l,a]=dict(depth=d,load=l,label=a,**dict(zip(('rms','fov','offset','visible'),arr.mean(0))),
            ms50=np.median(cc),ms95=np.percentile(cc,95),ms99=np.percentile(cc,99),miss=sum(dr),n=len(dr),timely=1-np.mean(dr))
        alt='common_base' if a=='common_plan' else 'under_base' if a=='under_plan' else 'over_base' if a=='over_plan' else 'base'
        fx.append(dict(depth=d,load=l,label=a,base=alt,**interval(np.array(grouped[d,l,alt])[:,0]-arr[:,0])))
    savecsv(D/split/'table.csv',list(table.values()));savecsv(D/split/'effects.csv',fx)
    if not (D/split/'rgb').exists() or len(list((D/split/'rgb').glob('*.json')))!=len(values(split,'out')):return
    img=defaultdict(list);allim=[]
    for r in values(split,'rgb'):
        for z in r['rows']:
            k=(z['load'],z['area'],z['label']);allim.append(dict(family=r['family'],clip=r['clip'],**z))
            img[k,r['family']].append([z[q] for q in ('clean','expected','noisy','valid')])
    groups=defaultdict(list)
    for (k,f),vs in sorted(img.items()):groups[k].append(np.nanmean(np.array(vs,dtype=float),axis=0))
    scores={};fxrgb=[]
    for (l,a,m),vs in sorted(groups.items()):
        ar=np.array(vs);scores[l,a,m]=dict(load=l,area=a,label=m,**dict(zip(('clean','expected','noisy','valid'),ar.mean(0))))
        for j,metric in enumerate(('clean','expected','noisy','valid')):
            fxrgb.append(dict(load=l,area=a,label=m,metric=metric,**interval(ar[:,j]-np.array(groups[l,a,'base'])[:,j])))
    savecsv(D/split/'rgb-table.csv',list(scores.values()));savecsv(D/split/'rgb-effects.csv',fxrgb);savecsv(D/split/'rgb-frames.csv',allim)
    if split=='opened':
        l='dedicated';gain=table[1.,l,'base']['rms']-table[1.,l,'plan']['rms'];delta=scores[l,'target','plan']['expected']-scores[l,'target','base']['expected'];timely=table[1.,l,'plan']['timely']
        write(D/'gate.json',{'pass':bool(gain>=.01 and delta>0 and timely>=.95),'rms_gain':gain,'rgb_gain':delta,'timely':timely})
if __name__=='__main__':report(sys.argv[1])
