"""One RAW packet per call with cached image history and an arrival-gated telemetry prefix."""
from operating import *
from cfa import primary,History
def packed(c):
    q=np.asarray(c).reshape(-1,2).astype('u2');a=np.empty((len(q),3),'u1')
    a[:,0]=q[:,0]>>4;a[:,1]=q[:,1]>>4;a[:,2]=(q[:,0]&15)|((q[:,1]&15)<<4);return a.tobytes()
def unpack(blob):
    a=np.frombuffer(blob,'u1').reshape(-1,3).astype('u2');q=np.empty((len(a),2),'u2')
    q[:,0]=(a[:,0]<<4)|(a[:,2]&15);q[:,1]=(a[:,1]<<4)|(a[:,2]>>4);return q.reshape(H,W)
def allowed_pose(z,close):
    lim=np.searchsorted(z['imu_available_s'],close+1e-12,'right');cmdlim=np.searchsorted(z['body_command_available_s'],close+1e-12,'right')
    vals={k:v[:cmdlim if k.startswith('body_command') else lim] for k,v in z.items()}
    return sensor_history(vals)
class Stream:
    def __init__(self,method,net):
        self.method=method;self.net=net;self.history=History();self.ring=[];self.maps={};self.frame=0
    def push(self,packet,center,z):
        tic=time.perf_counter();code=unpack(packet);linear=fx.iv.corrected(code);rv=raw.to8(linear);_,filled,guide=primary(rv,50,20)
        aware=np.concatenate([filled,guide,self.history.update(guide,125)],axis=-1)[None]
        with raw.torch.inference_mode():x0=fx.iv.ev.output(self.net,aware,50,20,'video')[0]
        base=time.perf_counter()
        sens=allowed_pose(z,center+.010);b,pose,_,_=center_and_shutter(sens,[center]);gray=cv2.cvtColor(guide,cv2.COLOR_RGB2GRAY)
        j=self.frame;self.frame+=1
        self.ring=(self.ring+[dict(id=j,t=center,code=code,linear=linear,filled=filled,guide=guide,gray=gray,B=b[0],p=pose[0][0],r=pose[1][0])])[-4:]
        h=self.ring;gray=[a['gray'] for a in h];pp=(np.stack([a['p'] for a in h]),np.stack([a['r'] for a in h]));n=len(h)-1
        prep=time.perf_counter()
        if self.method=='sweep':
            start=max(0,n-2);inv,_=depth_sweep(gray[start:],(pp[0][start:],pp[1][start:]));h[-1]['inv']=inv[-1]
        elif self.method=='fixed4':h[-1]['inv']=.25
        if self.method=='rgb-past':
            first=h[0]['id'];self.maps={k:v for k,v in self.maps.items() if min(k)>=first}
            if n:
                pri=old_priors(sens[-1],[h[-2]['t'],h[-1]['t']])
                self.maps[j,j-1]=estimate(gray[-1],gray[-2],pri[1,0]);self.maps[j-1,j]=estimate(gray[-2],gray[-1],pri[0,1])
                for k in range(j-2,first-1,-1):
                    self.maps[j,k]=compound(self.maps[j,j-1],self.maps[j-1,k]);self.maps[k,j]=compound(self.maps[k,j-1],self.maps[j-1,j])
            maps={(a,b):self.maps[h[a]['id'],h[b]['id']] for a in range(len(h)) for b in range(len(h)) if a!=b}
        else:
            maps={}
            for k in range(n):
                for a,c in ((k,n),(n,k)):maps[a,c]=project_coords(pp,a,c,h[a]['inv'])[0]
        geom=time.perf_counter()
        if self.method=='rgb-past':
            x=x0.astype('f4');va=np.zeros_like(x);de=np.zeros_like(x)
            sigma=255*np.sqrt(np.maximum(guide.mean(2)/255,0)/125+9/125**2)
            for k,f in enumerate(h):
                if k==n:
                    weight=np.ones((H,W,1),'f4');err=f['filled'].astype('f4')-x
                else:
                    fw,rev=maps[n,k],maps[k,n];fb=np.linalg.norm(fw+warp(rev-GRID,fw)-GRID,axis=2)
                    diff=cv2.blur(cv2.absdiff(guide,warp(f['guide'],fw)).mean(2).astype('f4'),(5,5))
                    weight=(np.exp(-.5*((diff/(4+1.5*sigma))**2+(fb/1.5)**2))*raw.inside(fw))[...,None]
                    err=warp(f['filled'].astype('f4')-warp(x,rev),fw)
                va+=weight*err;de+=weight
            out=raw.to8(x+.25*va/(de+.75))
        else:
            rhs=np.zeros_like(x0,'f4');den=np.zeros_like(rhs);gu=[a['guide'] for a in h];rc=[a['code'] for a in h]
            for k,f in enumerate(h):
                m=raw.Map(W,H,None if k==n else maps[k,n],f['B'])
                w=raw.weighted(n,k,gu,rc,maps,20,50);rhs+=m.transpose(w*(f['linear']-m.forward(x0)));den+=m.transpose(w);m.close()
            out=raw.to8(x0.astype('f4')+rhs/(3.+den))
        end=time.perf_counter()
        return out,np.array([base-tic,prep-base,geom-prep,end-geom,end-tic])*1000
