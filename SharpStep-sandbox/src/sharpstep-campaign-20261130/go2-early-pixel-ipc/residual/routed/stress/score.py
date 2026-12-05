from stress_model import *
sys.path.insert(0,str(HERE.parent/'go2-motor-search'))
from aggregate import intervals
def main():
    ws=windows('test');b=np.array([w['block'] for w in ws]);modes=['native','late1','late5','late10','drop1of5'];res={};roll=[]
    for h in (20,50):
        cc={k:[] for k in modes};active={k:0 for k in modes}
        for w in ws:
            j=w['j']
            with np.load(STRESS/'replay/test'/f'{j}.npz') as raw,np.load(OUT/'records/test'/f'{j}.npz') as ref,np.load(ROUTE/'replay/test'/f'{j}.npz') as baseline:
                ids=ref['ids'+str(h)];y=ref['obs'+str(h)];np.testing.assert_array_equal(raw[f'native_{h}_routed'],baseline[f'{h}_routed'])
                for k in modes:
                    active[k]+=int(raw[k+'_active'])
                    if len(y):cc[k].append([err(raw[f'{k}_{h}_{a}'][ids],y).mean() for a in ('ordinary','routed')])
                    else:cc[k].append([np.nan,np.nan])
        res[h]={}
        for k in modes:
            s=np.array(cc[k]);native=np.array(cc['native']);res[h][k]=dict(active=active[k],ordinary=float(np.nanmean(s[:,0])),routed=float(np.nanmean(s[:,1])),improvement=intervals(s[:,0]-s[:,1],b),versus_native=intervals(native[:,1]-s[:,1],b))
    c=read(STRESS/'replay/test/clock.json');v=[x['sink_vs_nominal'] for x in c]
    write(STRESS/'results.json',dict(variants=res,all_variants_ontime50=sum(float(x)<=50 for x in v),n=len(c),latency_p50_p95=np.quantile(v,[.5,.95]).tolist()))
if __name__=='__main__':main()
