"""Frame/encoder independent body-yaw decision from delivered readings and past commands."""
import numpy as np
from scipy.spatial.transform import Rotation
F=138.;U=95.5;V=53.5
def goalrate(pkt,t):
    if pkt is None:return 0.
    frac=min((t-pkt['start'])/pkt['ramp'],(pkt['stop']-t)/pkt['ramp'],1.)
    return max(0.,frac)*pkt['vy']
def theta(uv):return np.arctan((uv[0]-U)/F)
def rotate(uv,a,b,ts,gyro):
    r=Rotation.identity();times=np.r_[a,ts[(ts>a+1e-10)&(ts<b-1e-10)],b]
    ids=(np.searchsorted(ts,times[:-1]+1e-10,side='right')-1).clip(0)
    for w,dt in zip(gyro[ids],np.diff(times)):r=r*Rotation.from_rotvec(w*dt)
    x=r.inv().apply([1.,(U-uv[0])/F,(V-uv[1])/F]);return np.arctan2(-x[1],x[0])
class Policy:
    def __init__(self,mode,system,depth):
        self.mode=mode;self.plant=system;self.d0=depth;self.commands=[];self.told=0.;self.side=0.;self.history=[]
    def use(self,t,frames,ts,gyro,vy,packet):
        mode=self.mode;self.commands.append((t,vy,self.commands[-1][2] if self.commands else 0.));n=len(self.commands)
        ct=np.array(self.commands)
        def last(at,col):return ct[max(0,np.searchsorted(ct[:,0],at+1e-10,side='right')-1),col]
        ly=self.plant['side'];lw=self.plant['yaw']
        f=-np.expm1(-(t-self.told)/ly['tau']);self.side+=f*(ly['gain']*last(self.told-ly['lag'],1)-self.side);self.told=t
        self.history.append(self.side)
        obs=[z for z in frames if z[0]<=t+1e-10 and z[1]>=t-.32]
        if not obs:self.commands[-1]=(t,vy,0.);return 0.,dict(frame=-1,ready=None)
        a=obs[-1];stamp,x=a[1],a[2];e0=theta(x);rawrate=0.;res=0.
        gyro_on=not mode.startswith('visual')
        if len(obs)>=2:
            b=obs[-2];ref=b[1];old=b[2];dt=stamp-ref;rawrate=np.clip((e0-theta(old))/dt,-3.,3.)
            if gyro_on:res=np.clip((e0-rotate(old,ref,stamp,ts,gyro))/dt,-2.,2.)
        e=(rotate(x,stamp,t,ts,gyro)+res*(t-stamp) if gyro_on else e0+rawrate*(t-stamp))
        if mode.startswith(('gyro','visual')):u=-float(mode.lstrip('gyrovisual'))/10*e
        else:
            d=max(.4,self.d0-.14*max(0.,t-.30));ks=np.cos(e)**2/d;kw=1+.15*ks
            oldtime=(a[1]+obs[-2][1])/2 if len(obs)>=2 else stamp
            idx=max(0,np.searchsorted(ct[:,0],oldtime,'right')-1)
            w=float(gyro[ts>=t-.045-1e-10,2].mean()) if len(ts) else 0.
            wo=float(gyro[(ts<=stamp+1e-10)&(ts>=oldtime-.05-1e-10),2].mean()) if np.any((ts<=stamp+1e-10)&(ts>=oldtime-.05-1e-10)) else w
            residual=float(np.clip(res-ks*(self.history[idx]+.15*wo),-1.6,1.6))
            cand=np.linspace(-.7,.7,29);angles=np.full(len(cand),e);omega=np.full(len(cand),w);lat=self.side
            cost=np.zeros(len(cand));af=-np.expm1(-.01/ly['tau']);aw=-np.expm1(-.01/lw['tau'])
            usepacket=packet if mode in ('plan','feedplan','wrong','late') else None
            for j in range(20):
                future=t+j*.01;look=future-ly['lag']
                request=last(look,1) if look<t-1e-10 else goalrate(usepacket,look) if usepacket else vy
                lat+=af*(ly['gain']*request-lat)
                wc=last(future-lw['lag'],2) if future-lw['lag']<t-1e-10 else cand
                omega+=aw*(lw['gain']*wc-omega)
                angles+=.01*(kw*omega+ks*lat+residual)
                cost+=(angles*angles+2*np.maximum(np.abs(angles)-.48,0)**2)/20
            if mode.startswith('feed'):
                u=-(7.2*e+ks*lat+residual)/(kw*max(lw['gain'],.15))
            else:
                cost+=.00014*(cand-self.commands[-1][2])**2+.00008*cand**2;u=cand[int(np.argmin(cost))]
        u=float(np.clip(u,-.7,.7));self.commands[-1]=(t,vy,u)
        return u,dict(frame=int(a[3]),ready=float(a[0]),center=float(stamp),angle=float(e),visual_rate=float(rawrate),
                      latest_gyro=float(ts[-1]) if gyro_on else None,plan=bool(mode in ('plan','feedplan','wrong','late') and packet is not None))
