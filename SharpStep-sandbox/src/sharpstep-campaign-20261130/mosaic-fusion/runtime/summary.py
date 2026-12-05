from pathlib import Path
import csv,json,sys
import numpy as np
D=Path(__file__).resolve().parent
def summarize(tag):
    rows=list(csv.DictReader((D/(tag+'.csv')).open()))
    def stats(r,k):
        v=np.asarray([float(x[k]) for x in r]);return dict(mean=v.mean(),p50_p95_p99=np.percentile(v,[50,95,99]).tolist(),
              ontime_10_20_33=[(v<=b).mean() for b in (10,20,1000/30)],max=v.max())
    def subset(r):
        out=dict(n=len(r),base=stats(r,'base_ready_ms'),candidate=stats(r,'final_ready_ms'),
        service_base=stats(r,'base_work_ms'),service_candidate=stats(r,'final_work_ms'),cpu=stats(r,'cpu_ms'),queue=stats(r,'queue_ms'))
        for m in ['base','final']:
            if m+'_max' in r[0]:
                out[m+'_max']=max(int(v[m+'_max']) for v in r)
                out[m+'_diff']=sum(int(v[m+'_diff']) for v in r)
                out[m+'_over1']=sum(int(v[m+'_over1']) for v in r)
        for t in (10.,20.,1000/30):
            stages=['final' if float(v['final_ready_ms'])<=t else 'base' if float(v['base_ready_ms'])<=t else None for v in r]
            out['decision_'+str(round(t,2))]=dict(final=stages.count('final'),base=stages.count('base'),miss=stages.count(None))
        return out
    res=dict(all=subset(rows),full_history=subset([v for v in rows if int(v['j'])>=3]),startframe=subset([v for v in rows if int(v['j'])==0]),first=rows[0],doses={})
    for l in (50,200,1000):
        rr=[v for v in rows if int(v['light'])==l]
        vals=np.asarray([[float(v['base_db']),float(v['final_db'])] for v in rr])
        d=vals[:,1]-vals[:,0]
        ro=np.asarray([np.mean([d[i] for i,v in enumerate(rr) if v['key']==key]) for key in sorted({v['key'] for v in rr})])
        res['doses'][l]=dict(n=len(rr),base=vals[:,0].mean(),final=vals[:,1].mean(),gain=d.mean(),
             gain_route_range=[ro.min(),ro.max()],gained_routes=int((ro>0).sum()))
        for t in (10,20,1000/30):
            accepted=[(i,float(v['final_ready_ms'])<=t) for i,v in enumerate(rr) if float(v['base_ready_ms'])<=t]
            res['doses'][l]['rgb_'+str(round(t,2))]=dict(received=len(accepted),candidate=sum(flag for _,flag in accepted),
                gain=sum(d[i]*flag for i,flag in accepted)/max(1,len(accepted)))
    (D/(tag+'.json')).write_text(json.dumps(res,indent=1)+'\n')
    print(tag,res['all']['n'],res['all']['base']['p50_p95_p99'],res['all']['candidate']['p50_p95_p99'],res['all']['decision_33.33'])
    print('quality',[(k,v['gain']) for k,v in res['doses'].items()]); print('fidelity',[(k,v) for k,v in res['all'].items() if k.endswith(('max','diff','over1'))])
if __name__=='__main__':summarize(sys.argv[1])
