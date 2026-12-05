import json,os,sys,time
import cv2,numpy as np,torch
from register import HERE
from modules import ev,write
from streams import Images,get_data
from third_pass import probe,chain

def score(q,refs):
    if q is None:return dict(ok=False,pose=None,errors={str(k):float(np.rad2deg(r.magnitude())) for k,r in refs.items()},inverse=None)
    return dict(ok=True,pose=q.as_rotvec().tolist(),errors={str(k):float(np.rad2deg((r.inv()*q).magnitude())) for k,r in refs.items()},
                inverse=float(np.rad2deg((refs[0.]*q).magnitude())))

def third(kind,w,bank,raw):
    t=time.perf_counter_ns();ims=Images(w,kind,bank);stages=[]
    sol,name=probe(ims,0,len(w['tl'])-4)
    stages.append([kind+'-whole',name,(time.perf_counter_ns()-t)*1e-6,sol is not None])
    if sol is None:
        sol,paths=chain(ims)
        stages.append([kind+'-chain',paths,(time.perf_counter_ns()-t)*1e-6,sol is not None])
    if sol is None and kind=='clahe':
        sol,paths=chain(raw)
        stages.append(['raw-chain',paths,(time.perf_counter_ns()-t)*1e-6,sol is not None])
    ms=(time.perf_counter_ns()-t)*1e-6
    return dict(result=score(sol,w['ref']),ms=ms,stages=stages)

def run(stage,lane,n):
    cv2.setNumThreads(1);torch.set_num_threads(2);bank=ev.weights(841135,['task'])
    design=json.loads((HERE/'design.json').read_text())
    rec=([(stage,x) for x in design[stage]] if stage!='anymal' else
         [(tag,x) for tag,v in design['anymal'].items() for x in v])
    for k,(src,line) in enumerate(rec):
        if k%n!=lane:continue
        dst=HERE/'results'/stage/src/f"{line['b']}-{line['i']}.json"
        if dst.exists():continue
        t=time.perf_counter_ns();w=get_data(src,line);decode=(time.perf_counter_ns()-t)*1e-6
        t=time.perf_counter_ns();raw=Images(w,'raw',None);s,p=probe(raw,0,len(line['ids'])-1);rawms=(time.perf_counter_ns()-t)*1e-6
        row=dict(src=src,stage=stage,**line,decode_ms=decode,raw_ms=rawms,raw_path=p,raw=score(s,w['ref']),
                 non_neural=None,neural=None)
        if s is None:
            # Rotate order by preassigned window ID to avoid giving either method the warm cache throughout.
            for method in (['clahe','network'] if k%2==0 else ['network','clahe']):
                row['non_neural' if method=='clahe' else 'neural']=third(method,w,bank,raw)
        write(dst,row)
        print(stage,src,line['b'],line['i'],flush=True)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
