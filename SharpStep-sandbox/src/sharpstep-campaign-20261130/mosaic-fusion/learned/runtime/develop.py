from engine import *
import os,time,json,sys
from scorer import BurstScorer
from oldval import encode
from cfa import mosaic
SRC=ca.CFA.parent/'causal-frame-fusion/independent'
def run(light,arm,threads,workers,check=False):
    eng=Engine(arm,threads,workers);rows=[];diff=[];last=[]
    for key in ('0001','0012') if not check else ('0001',):
        raw=np.load(SRC/'images'/key/'38.npz')[f'raw_{light}_{LEVELS[light]}'][-12:]
        raw=np.stack([mosaic(v) for v in raw]);eng.reset()
        if check:
            ref=BurstScorer(threads).predict_sequence(raw,light,LEVELS[light],('rgb','base'))
        for i,v in enumerate(raw):
            arr=encode(v,'u16le');stage={}
            t=time.perf_counter_ns()
            detail=eng.process(arr,i,light,LEVELS[light],lambda f,s,y:stage.update({s:y}))
            ms=(time.perf_counter_ns()-t)/1e6
            if i>=3:rows.append(dict(total=ms,**detail))
            if check and arm=='rgb':
                for s in ('base','candidate'):
                    err=np.abs(stage[s].astype('i2')-ref['rgb' if s=='candidate' else 'base'][i]);diff.append((s,int(err.max()),float((err!=0).mean())))
    eng.close()
    return dict(p50={k:float(np.median([r[k] for r in rows])) for k in rows[0]},p95=float(np.percentile([r['total'] for r in rows],95)),diff=diff)
if __name__=='__main__':
    os.sched_setaffinity(0,{2,4,6,7});cv2.setNumThreads(1)
    if len(sys.argv)>1:
        print(json.dumps(run(50,'rgb',2,4,True)),flush=True)
    else:
        out={}
        for arm in ('rgb','base_refit','detail_planes','base'):
            for threads in ((1,2,3) if arm!='detail_planes' else (1,)):
                u=run(50,arm,threads,4);out[f'{arm}-{threads}']=u;print(arm,threads,u,flush=True)
        (HERE/'development.json').write_text(json.dumps(out,indent=1)+'\n')
