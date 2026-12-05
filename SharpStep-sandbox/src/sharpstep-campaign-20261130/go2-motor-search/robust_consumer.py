from windows import *
sys.path.insert(0,str(HERE))
from aggregate import intervals
from search import ncc,metrics
MODES=['base','guard5','guard10','guard20','motor10','motor20','no_legs','no_accel','no_legs_accel']
def lane(arg):
    i=arg;os.sched_setaffinity(0,{(16,18,20)[i]});cv2.setNumThreads(1)
    ws=[w for w in read(HERE/'design.json')['windows'] if w['split']=='test'][i::3];arch=archive();cfg=read(HERE/'FROZEN.json');r=cfg['radius'];th=cfg['threshold'];rec=[]
    for w in ws:
        j=w['j'];im=images(w,arch);obs={}
        with np.load(HERE/'records/test'/f'{j}.npz') as z:
            p=z['uv'];ids=z['ids'];y=z['observed'];age=float(z['age'])
            if not len(ids):continue
            for g in MODES:
                for a in ('current','sensor'):
                    k=g+'_'+a;out,sc=ncc(im[2][0],im[3][0],p,z['init_'+k],r);obs[k]=metrics(out,sc,th,ids,y)[:3]
        rec.append((j,w['block'],age,obs))
    return rec
def main():
    with ProcessPoolExecutor(3) as pool:out=sorted([row for lane_rows in pool.map(lane,[0,1,2]) for row in lane_rows])
    b=np.array([v[1] for v in out]);age=np.array([v[2] for v in out]);value={k:np.stack([v[-1][k] for v in out]) for k in out[0][-1]};n=['correct','false','reject'];res={}
    for g in MODES:
        s=value[g+'_sensor'];c=value[g+'_current'];res[g]=dict(sensor=s.mean(0).tolist(),motor=c.mean(0).tolist(),diff={k:intervals(c[:,i]-s[:,i],b) for i,k in enumerate(n)})
    ctx={}
    ix=age<=.020;d=value['base_current']-value['base_sensor']
    for k,i in [('recent',ix),('static',age>.100)]:
        ctx[k]={q:intervals(d[i,j],b[i]) for j,q in enumerate(n)}
    best=max(['base_sensor','no_legs_sensor','no_accel_sensor','no_legs_accel_sensor'],key=lambda x:value[x][:,0].mean())
    result=dict(modes=res,states=ctx,order=n,descriptive_best_simple=best,full_motor_minus_best_simple={k:intervals(value['base_current'][:,i]-value[best][:,i],b) for i,k in enumerate(n)})
    write(HERE/'robust-consumer.json',result)
if __name__=='__main__':main()
