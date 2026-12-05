from burst_replay import *
import os,time
optics=pm.photo.__globals__['optics']
W,H=480,364;w,h=160,121
x,y=np.meshgrid(np.arange(W,dtype='f4'),np.arange(H,dtype='f4'))
xs,ys=np.meshgrid(np.arange(w,dtype='f4'),np.arange(h,dtype='f4'))
def shrink(im):
    return cv2.GaussianBlur(cv2.resize(cv2.cvtColor(im,cv2.COLOR_RGB2GRAY),(w,h),interpolation=cv2.INTER_AREA),(3,3),.65)
def fastmerge(raw,dose):
    # All n actual reads have arrived at the emulated exposure close. Output uses a single full-size sampling of every read.
    low=[shrink(i) for i in raw];cur=low[-1];n=len(raw);sig=3+255*np.sqrt(cur.astype('f4')/(255*dose)+9/dose**2)
    total=raw[-1].astype('f4');weight=np.ones((H,W),'f4')
    for prev,r in zip(low[:-1],raw[:-1]):
        di=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST);f=di.calc(cur,prev,None)
        us,vs=xs+f[...,0],ys+f[...,1]
        l=cv2.remap(prev,us,vs,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        e=cv2.blur(cv2.absdiff(cur,l).astype('f4'),(3,3));conf=np.exp(-.5*(e/sig)**2)*((us>=0)&(us<=w-1)&(vs>=0)&(vs<=h-1))
        m=cv2.resize(f,(W,H));u=x+m[...,0]*(W/w);v=y+m[...,1]*(H/h)
        rr=cv2.remap(r,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        ww=cv2.resize(conf,(W,H));total+=rr*ww[...,None];weight+=ww
    im=pm.byte(total/weight[...,None]);return optics.filter_rgb_exact.__globals__['filter_image'](np.ascontiguousarray(im),dose*n,8,'columns_exact')
def rawdata(ride,win,variant):
    key=f"{win['block']}-{win['window']}"
    with np.load(P/'obs'/ride/(key+'.npz')) as z:L=z['rgb'];ts=z['ts'];ids=z['ids']
    packets=[np.asarray(q)-ids[0] for q in win['packets']];target=L[[q[-1] for q in packets]]
    raw=[[perturb(L[j],200/len(q) if variant=='equal' else 200,ids[j],ride) for j in q] for q in packets]
    return raw,target,ts,packets
def scorewin(ride,w):
    out=P/'fast-windows'/ride/f"{w['block']}-{w['window']}.json"
    if out.exists():return
    rows={};times={}
    for variant in ('equal','extra'):
        data,target,_,_=rawdata(ride,w,variant);imgs=[];elapsed=[]
        for a in data:
            t=perf_counter_ns();imgs.append(fastmerge(a,200/len(a) if variant=='equal' else 200));elapsed.append((perf_counter_ns()-t)/1e6)
        rows[variant]=score(np.stack(imgs),target);times[variant]=elapsed
    io.write(out,dict(results=rows,timing=times))
def lane3(args):
    i,ride=args;io.bind(i)
    for w in io.read(P/'design.json')[ride][i::4]:scorewin(ride,w)
if __name__=='__main__':
    with ProcessPoolExecutor(4) as q:list(q.map(lane3,[(i,sys.argv[1]) for i in range(4)]))
