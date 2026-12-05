"""Pre-exposure address estimates. Packet-free methods get the applied request as soon as it actually changes."""
from pathlib import Path
import numpy as np
from sample import H,read,grid
from controller import F,MID,angular,measured_rotation
CO=read(H/'response.json')['from_onset_ms'];AGE=np.array([int(k) for k in CO]);AX=np.array(list(CO.values()))
def theta(dt):
    return np.array([np.interp(dt*1000,AGE,axis,left=0.) for axis in AX.T])
def jac(xy):
    x,y=(xy-MID)/F
    return F*np.array([[y,-x*y,1+x*x],[-x,-1-y*y,x*y]])
def clocks(c):
    return dict(prev_close=c-1/30+.004-.004,frame_start=c-.004-.000001-.004,
             prev_close_zero=c-1/30+.004,prev_close_ten=c-1/30+.004-.010,
             frame_zero=c-.004-.000001,frame_ten=c-.004-.000001-.010,lead20=c-.020,lead35=c-.035,lead55=c-.055,lead75=c-.075,
             complete=c+.004)
def inputs(z,cut):
    first=int(z['first']);goal=int(z['goal']);end=z['target'].item();b=z['onset'].item()
    times=grid();j=int(np.flatnonzero(times+.012<=cut+1.e-9)[-1]);j=min(goal-1,j)
    j0=j-first;assert 1<=j0<len(z['track']) and times[j]+.012<=cut+1.e-9
    xy=z['track'][j0];old=z['track'][j0-1];good=bool(z['good'][j0])
    now=times[j];past=times[j-1];t=z['t'];eligible=t<=cut+1e-10;t=t[eligible];imu=z['imu'][eligible];assert len(t)>0
    measured=measured_rotation(t,imu[:,:3],now,end,cut);r0=measured_rotation(t,imu[:,:3],past,now,cut)
    residual=(xy-angular(r0,old[None])[0]) if good else np.zeros(2)
    base=angular(measured,xy[None])[0]+residual*((end-now)/(now-past))
    # Remove command-specific rotation already contained in the measured angular path and held angular velocity.
    clipped=min(end,cut)
    ahead=max(0.,end-clipped)
    slope=(theta(clipped-b)-theta(clipped-b-.005))/.005
    nonlinear=theta(end-b)-theta(max(now,clipped)-b)-slope*ahead
    D=jac(xy)@nonlinear
    cmd_t=z['cmd_t'];ci=int(np.searchsorted(cmd_t,cut+1.e-10,'right')-1)
    active=float(z['cmd'][ci,2]);old_u=float(z['old_u']);prior=active if cut>=b-1e-9 else 0.
    announced=float(z['future_u']) if cut>=z['receipt'].item()-1.e-9 else prior
    bad=0. if np.isclose(announced,old_u,atol=.01) else (-old_u if abs(announced)<.01 else old_u)
    if cut>=b-1e-9:
        assert np.isclose(active,announced,atol=1.e-5)
        announced=bad=prior=active
    elif cut<z['receipt'].item()-1.e-9:
        announced=bad=prior
    f=np.r_[(xy-MID)/100.,(xy-old)/8.,residual/4.,imu[-1,:3],imu[-1,:3]-imu[max(0,len(imu)-4),:3],
            imu[-1,3:]/10.,z['cmd'][ci,0],old_u,(end-now)*20,(end-cut)*20,max(0.,cut-b)*20]
    return dict(gyro=base,current=base+D*active,blind=base+D*prior,inc=D*(announced-prior),bad=D*(bad-prior),all_predictions=[base+D*u for u in (old_u,0.,-old_u)],
           strong_source=list(xy),features=f,seen=good,last=j,cut=cut,act=active,b=b)
def fit(X,Y):
    x=np.asarray(X);y=np.asarray(Y);mu=x.mean(0);sd=np.maximum(x.std(0),.03);u=np.clip((x-mu)/sd,-5,5);ym=y.mean(0)
    w=np.linalg.solve(u.T@u/len(x)+.3*np.eye(x.shape[1]),u.T@(y-ym)/len(x))
    return dict(mu=mu.tolist(),sd=sd.tolist(),ym=ym.tolist(),w=w.tolist())
def calc(r,m):
    return np.asarray(m['ym'])+np.clip((r['features']-m['mu'])/m['sd'],-5,5)@m['w']
