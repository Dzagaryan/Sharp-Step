"""One causal physical RAW-code-to-output call per frame, charged individually for each policy."""
import time
from physical_io import *
from physical_prior import Sensor
from physical_model import *
def seq(mode,raw,right,ts,d,rig,cam,prior,bank):
    ph=[];gray=[];sd=[];conf=[];pvis=[];maps=[];confidence=[];tim=[];imgs=[]
    for j,t in enumerate(ts):
        tic=time.perf_counter_ns();im=photo(raw[j:j+1],200,8)[0];g=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY)
        ph.append(im);gray.append(g);sensor=Sensor(d,rig,ts[:j+1],prior);pose=sensor.query(ts[:j+1]);_,q=sensor.query(np.array([t-.008,t]))
        guidance=np.rint(np.clip(128+12*(cam.transform(q[0].T@q[1],[0,0,0],4.)-GRID),0,255)).astype('u1')
        if mode!='g':
            rhs=photo(right[j:j+1],200,8)[0]
            if mode=='s':z,_=cam.stereo(im,rhs,False)
            else:
                z,cf,_=cam.stereo(im,rhs);conf.append(cf)
            sd.append(z)
            if mode!='s':
                if j:
                    v=cam.refine(gray[-2:],sd[-2:],conf[-2:],(pose[0][-2:],pose[1][-2:]))[0][-1]
                    pvis.append(pvis[-1]+v)
                else:pvis.append(np.zeros(3))
                visual=(np.array(pvis),pose[1])
        mid=time.perf_counter_ns()
        if j==0:h=im
        else:
            def direction(a,b):
                if mode=='s':base=cam.map(pose,a,b,sd[a])
                elif mode=='zt_dis':base=cam.map(visual,a,b,sd[a])
                else:base=cam.map(pose,a,b,4.,True)
                return dis(gray[a],gray[b],base)
            m,f=direction(j,j-1),direction(j-1,j)
            e=np.linalg.norm(m+warp(f-GRID,m)-GRID,axis=2);reliability=np.exp(-.5*(e/1.25)**2)*inside(m)
            maps=[m]+[m+warp(k-GRID,m) for k in maps[:2]];confidence=[reliability]+[reliability*warp(k,m) for k in confidence[:2]]
            total=im.astype('f4');weight=np.ones(g.shape,'f4')
            for n,(where,valid) in enumerate(zip(maps,confidence),1):
                warped,w=normalized(im,ph[j-n],where,valid,200);total+=w[...,None]*warped;weight+=w
            h=byte(total/weight[...,None])
            if mode=='select':
                total=im.astype('f4');weight=np.ones(g.shape,'f4')
                for k in range(j-1,max(-1,j-4),-1):
                    m=cam.map(visual,j,k,sd[j]);f=cam.map(visual,k,j,sd[k])
                    e=np.linalg.norm(m+warp(f-GRID,m)-GRID,axis=2)
                    a,w=normalized(im,ph[k],m,np.exp(-.5*(e/1.25)**2)*inside(m),200);total+=w[...,None]*a;weight+=w
                direct=byte(total/weight[...,None]);beta=conf[j]*np.clip(((weight-1.)/min(j,3)-.2)/.48,0,1)
                h=byte(h.astype('f4')+(direct.astype('f4')-h)*beta[...,None])
        before_net=time.perf_counter_ns();x=np.concatenate((raw[j],im,h,guidance),axis=2)[None]
        imgs.append(nn.output(bank,x,200,8)['motion'][0]);end=time.perf_counter_ns()
        tim.append([(mid-tic)/1.e6,(before_net-mid)/1.e6,(end-before_net)/1.e6,(end-tic)/1.e6])
    return np.array(imgs),tim
def main():
    bind(0);torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
    d,rig=info('short');k,fb,sl=crop_rig(rig,'central');cam=Camera(k,fb);bank=nn.weights(841135,['motion']);prior=read(P/'prior.json')
    stages={m:[] for m in ['g','s','zt_dis','select']};qc=[]
    for j in (0,1):
        with np.load(P/'observations/short'/f'0-{j}.npz') as z:
            L=z['L'][:,sl[0],sl[1]];R=z['R'][:,sl[0],sl[1]];ts=z['lt']
        seed=414224+j*1217;raw=noisy(L,seed);right=noisy(R,seed+987651);base=read(P/'scores/short'/f'0-{j}-central-0.json')
        for rep in range(2):
            for m in np.random.default_rng(7633+j*2+rep).permutation(list(stages)):
                im,tim=seq(m,raw,right,ts,d,rig,cam,prior,bank)
                if rep:
                    stages[m].extend(tim)
                    mse=((im.astype('f4')-L)**2).mean((1,2,3));delta=(10*np.log10(255**2/mse)).mean()-base['methods'][m]['rgb']['all']['db']
                    qc.append(dict(m=m,delta=delta));assert abs(delta)<.002,delta
    cost={m:dict(median_ms=np.median(arr,axis=0).tolist(),p95_ms=np.quantile(arr,.95,axis=0).tolist(),
        overdue=(np.array(arr)[:,-1]>1000/30).mean(),samples=arr) for m,arr in stages.items()}
    write(P/'runtime.json',dict(cpu=2,phases=['sensors/Photon/stereo','registration/fusion','network','all'],methods=cost,score_delta=qc))
if __name__=='__main__':main()
