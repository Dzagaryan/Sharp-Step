from model import *
import importlib.util
def intervals():
    pp=HERE.parent/'go2-motor-search/aggregate.py'
    sys.path.insert(0,str(pp.parent))
    sp=importlib.util.spec_from_file_location('go2_search_agg',pp);x=importlib.util.module_from_spec(sp);sp.loader.exec_module(x)
    return x.intervals
def main():
    key=intervals();split=sys.argv[1]
    d,K=source_data();ws=windows(split);c=read(OUT/'replay'/split/'clock.json');times={x['j']:x for x in c}
    idx=np.flatnonzero(np.r_[False,np.any(np.diff(d['cmd'],axis=0)!=0,axis=1)]);changed=d['ct'][idx]
    ages=np.array([w['clock']-.0025-changed[np.searchsorted(changed,w['clock']-.0025,'right')-1] for w in ws]);blocks=np.array([w['block'] for w in ws])
    modes={'recent':ages<=.020,'20_to_100':(ages>.020)&(ages<=.100),'static':ages>.100}
    end_before=[];data={};speed={};engine=ResidualScorer();arch=archive();cv2.setNumThreads(1)
    examples=[next(w['j'] for w in ws if w['block']==b) for b in np.unique(blocks)]
    maxerr=0;count=0
    for h in (20,50):
        baseerr=[];motorerr=[];nref=[]
        for w in ws:
            j=w['j'];clock=times[j];direc=HERE if split=='val' else OUT
            with np.load(OUT/'replay'/split/f'{j}.npz') as raw,np.load(direc/'records'/split/f'{j}.npz') as ref:
                ids=ref['ids'+str(h)];y=ref['obs'+str(h)]
                b=raw[f'{h}_ordinary'];m=raw[f'{h}_motor'];nref.append(len(ids))
                baseerr.append(err(b[ids],y).mean() if len(ids) else np.nan);motorerr.append(err(m[ids],y).mean() if len(ids) else np.nan)
                if h==50 and j in examples:
                    img=images(w,arch);ix,uv=assign_fast(img[0][0]);np.testing.assert_array_equal(raw['past_id'],ix)
                    cut=w['clock']-.0025;prefix={}
                    for ck,n in [('it','iv'),('st','legs'),('ct','cmd')]:
                        keep=(d[ck]<=cut)&(d[ck]>cut-.35);prefix[ck]=d[ck][keep];prefix[n]=d[n][keep]
                    pp=observed(img[0][0],img[1][0],uv,w['t'][1],w['t'][2],w['clock'],prefix,K)
                    op=engine.evaluate(pp,prefix,w['t'][2],w['clock'],K)
                    for tag,v in op.items():
                        if len(v):maxerr=max(maxerr,float(abs(v-raw[tag]).max()))
                    count+=len(ix)
        dif=np.array(baseerr)-np.array(motorerr);mixed=np.where(ages<=.020,dif,0);mixed[np.isnan(dif)]=np.nan
        data[h]=dict(aggregate=key(dif,blocks),by_age={k:dict(n_assigned=int(g.sum()),n_with_labels=int(np.sum(g&(np.array(nref)>0))),n_points=int(np.sum(np.array(nref)[g])),effect=key(dif[g],blocks[g])) for k,g in modes.items()},age_routing=key(mixed,blocks))
    for k,j in [('prior_end_vs_nominal','prior_begin_vs_nominal'),('current_received_vs_nominal','published_vs_nominal'),('lk_done_vs_nominal','current_received_vs_nominal'),('compute_done_vs_nominal','lk_done_vs_nominal'),('sink_vs_nominal','compute_done_vs_nominal'),('sink_vs_nominal','published_vs_nominal')]:
        v=[x[k]-x[j] for x in c];speed[k+' minus '+j]=np.quantile(v,[.5,.95,1]).tolist()
    assert maxerr<1e-8
    write(OUT/f'audit-{split}.json',dict(regimes=data,host_stage_ms=speed,independent_truncated_input_points=count,max_diff_px480=maxerr,endpoints=len(c),hostload_range=[min(x['host_load'] for x in c),max(x['host_load'] for x in c)]))
if __name__=='__main__':main()
