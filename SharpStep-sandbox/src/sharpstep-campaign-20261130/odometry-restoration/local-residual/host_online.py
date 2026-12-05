"""One real online CPU call per frame, from buffered new sensor bytes to complete neural RGB."""
import importlib.util
from analyze_geometry import *
from geometry_estimator import depths,improve_translation
from clock_fit import shifts,causal_pose
class Stream:
    def __init__(self,mode,bank):
        self.mode=mode;self.bank=bank;self.frames=[];self.gray=[];self.depth=[];self.rel=[];self.p=[];self.r=[];self.pv=[]
        self.prior=[];self.pc=[];self.stages=[]
    def add(self,left,right,sensors,t,par,th):
        tic=time.perf_counter_ns();close=t+.004
        # CPU reference recomputes from the delivered prefix; an incremental odometer would reduce this charge.
        q={k:(v[sensors['body_command_available_s']<=close+1e-12] if k.startswith('body_command') else v[sensors['imu_available_s']<=close+1e-12]) for k,v in sensors.items()}
        path,lstate=shifts(q,par,th,1.,1.)
        pa,ra=causal_pose(path,lstate,np.array([t-.004,t,t+.004]),np.full(3,close))
        self.p.append(pa[1]);self.r.append(ra[1]);measured=(np.array(self.p),np.array(self.r))
        shift=np.rint(np.clip(128.+12.*(rotation_map(ra[0].T@ra[2])-GRID),0.,255.)).astype('u1')
        frame=photo(left[None],200,8)[0];gray=cv2.cvtColor(frame,cv2.COLOR_RGB2GRAY)
        self.frames.append(frame);self.gray.append(gray);j=len(self.gray)-1
        if self.mode!='g':
            pr=photo(right[None],200,8)[0]
            z,conf,_=depths(frame,pr);self.depth.append(z);self.rel.append(conf)
            if j:
                delta=improve_translation(self.gray[-2:],self.depth[-2:],self.rel[-2:],(measured[0][-2:],measured[1][-2:]))[0][0][-1]
                self.pv.append(self.pv[-1]+delta)
            else:self.pv.append(np.zeros(3))
        middle=time.perf_counter_ns()
        if j==0:h=frame
        else:
            local=(np.array(self.pv),np.array(self.r))
            def prior(j,k):
                if self.mode=='zt_dis':base=project(local,j,k,self.depth[j])
                else:base=project(measured,j,k,4.,rotate_only=True)
                return dis(self.gray[j],self.gray[k],base)
            m,f=prior(j,j-1),prior(j-1,j)
            fb=np.linalg.norm(m+warp(f-GRID,m)-GRID,axis=2)
            c=np.exp(-.5*(fb/1.25)**2)*inside(m)
            maps=[m]+[m+warp(k-GRID,m) for k in self.prior[:2]]
            conf=[c]+[c*warp(k,m) for k in self.pc[:2]]
            self.prior,self.pc=maps,conf
            raw=frame.astype('f4');tot=raw.copy();weight=np.ones(gray.shape,'f4')
            for d,(where,valid) in enumerate(zip(maps,conf),1):
                warped,good=normalized(frame,self.frames[j-d],where,valid,200);tot+=warped*good[...,None];weight+=good
            h=byte(tot/weight[...,None])
            if self.mode=='select':
                total=raw.copy();wg=np.ones(gray.shape,'f4')
                for k in range(j-1,max(-1,j-4),-1):
                    r,tr=relative(local,j,k);m=map_metric(r,tr,self.depth[j])[0]
                    r,tr=relative(local,k,j);f=map_metric(r,tr,self.depth[k])[0]
                    e=np.linalg.norm(m+warp(f-GRID,m)-GRID,axis=2)
                    c=np.exp(-.5*(e/1.25)**2)*inside(m)
                    ali,good=normalized(frame,self.frames[k],m,c,200);total+=ali*good[...,None];wg+=good
                direct=byte(total/wg[...,None])
                weight=self.rel[j]*np.clip(((wg-1.)/min(j,3)-.2)/.48,0,1)
                h=byte(h.astype('f4')+(direct.astype('f4')-h)*weight[...,None])
        before_net=time.perf_counter_ns()
        x=np.concatenate((left,frame,h,shift),axis=2)[None]
        pred=nn.output(self.bank,x,200,8)['motion'][0];end=time.perf_counter_ns()
        self.stages.append([(middle-tic)/1.e6,(before_net-middle)/1.e6,(end-before_net)/1.e6,(end-tic)/1.e6])
        return pred
def main():
    bind(0);torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
    bank=nn.weights(841135,['motion']);config=read(H/'fk.json')
    par=np.array(config['params']);th=config['threshold_n'];key='0001'
    with np.load(SRC/'motion'/(key+'.npz')) as z:
        fields=('imu_measured_s','imu_available_s','proprioception_measured_s','proprioception_available_s',
                    'joints','imu','contacts_n','body_command_available_s','body_command_m_s_rad_s')
        sensors={k:z[k] for k in fields}
    costs={m:[] for m in ['g','zt_dis','select']};checks=[]
    for start in (38,98):
        with np.load(SRC/'images'/key/f'{start}.npz') as l,np.load(P/'train-stereo'/key/f'{start}.npz') as r:
            raw=l['raw_200_8'][-12:];right=r['raw_200_8'];ts=l['centers'][1:];sharp=l['sharp'][1:]
        gt=read(P/'train'/key/f'{start}.json')['rows']
        for rep in range(3):
            for m in np.random.default_rng(start+rep).permutation(list(costs)):
                stream=Stream(m,bank);pred=[]
                for j,t in enumerate(ts):pred.append(stream.add(raw[j],right[j] if m!='g' else None,sensors,t,par,th))
                if rep:
                    costs[m]+=stream.stages
                    loss=((np.array(pred).astype('f4')-sharp)**2).mean((1,2,3))
                    delta=float(np.mean(10*np.log10(255**2/loss))-gt[m]['local']['all']['db']);checks.append(dict(m=m,start=start,rep=rep,db_delta=delta))
                    assert abs(delta)<.002,delta
    result={}
    for m,rows in costs.items():
        vals=np.array(rows)
        result[m]=dict(median_ms=np.median(vals,axis=0).tolist(),p95_ms=np.quantile(vals,.95,axis=0).tolist(),over_fraction=(vals[:,-1]>1000/30).mean(),samples_ms=rows)
    write(P/'online-runtime.json',dict(cpu=2,threads=1,stages=['sensor_and_photo','warp_fusion','full_network','total'],methods=result,agreement=checks))
if __name__=='__main__':main()
