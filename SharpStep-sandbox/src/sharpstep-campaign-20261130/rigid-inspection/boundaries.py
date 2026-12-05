from setup import *
from scipy.spatial.transform import Rotation
from collections import defaultdict
import csv,sys
def compute(split):
    d=D/split;cases=read(d/'design.json');rows=list(csv.DictReader((d/'routes.csv').open()));base=read(D/'gate.json')['best'];sid=read(D/'system.json')
    ss=defaultdict(list);measures=[]
    for c in cases['clips']:
        rc=[r for r in rows if r['clip']==c['clip_id']]
        b=next(float(r['error']) for r in rc if r['arm']==base);p=next(float(r['error']) for r in rc if r['arm']=='plan')
        oracle=min(float(r['error']) for r in rc)
        ss[c['family']].append([b,p,oracle]);source=d/'runs'/c['clip_id']/base/'physics/trajectory.npz'
        if not source.exists():continue
        with np.load(source) as ph:
            t=ph['time_s'];cmd=ph['command'][0];g=ph['imu'][0,:,:3]
            R=Rotation.from_quat(ph['camera_orientation_wxyz'][0][:,[1,2,3,0]])
            v=R.inv().apply(np.gradient(ph['camera_position_m'][0],.005,axis=0))-np.cross(g,[.15,0,.15])
            mask=(t>=c['packet']['issue'])&(t<=c['packet']['start']+.74+1e-10)
            sample=[]
            for name,col,truth in [('side',1,v[:,1]),('yaw',2,g[:,2])]:
                o=sid[name];prev=0;ys=[];lag=int(round(o['lag']/.005));alpha=-np.expm1(-.005/o['tau'])
                for i in range(len(t)):
                    ys.append(prev);prev+=alpha*(o['gain']*cmd[max(0,i-lag),col]-prev)
                err=np.array(ys)[mask]-truth[mask]
                sample.append(dict(channel=name,rmse=float(np.sqrt(np.mean(err**2))),actual_mean=float(np.mean(truth[mask])),model_mean=float(np.mean(np.array(ys)[mask]))))
            measures.append(dict(clip=c['clip_id'],rows=sample))
    mat=np.array([np.mean(v,axis=0) for v in ss.values()]);g=mat[:,0]-mat[:,2]
    write(d/'envelope.json',dict(families=len(mat),best_fixed=base,mean_sensor=mat[:,0].mean(),mean_plan=mat[:,1].mean(),per_route_hindsight=mat[:,2].mean(),
        additional_finite_menu_vs_best=g.mean(),family_gain_vs_model_hindsight=(mat[:,1]-mat[:,2]).mean(),actual_model_checks=measures))
if __name__=='__main__':compute(sys.argv[1])
