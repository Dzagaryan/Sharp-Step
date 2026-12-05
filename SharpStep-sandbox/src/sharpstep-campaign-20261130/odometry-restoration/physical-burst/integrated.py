from burst_replay import *
def simulate(ride,w,d,rig,bank,prior):
    key=f"{w['block']}-{w['window']}";out=P/'integrated-windows'/ride/(key+'.json')
    if out.exists():return
    with np.load(P/'obs'/ride/(key+'.npz')) as z:L=z['rgb'];ts=z['ts'];ids=z['ids']
    packet=[np.asarray(q)-ids[0] for q in w['packets']];end=np.array([q[-1] for q in packet]);target=L[end]
    shape(*L.shape[1:3]);cam=Camera(rig['K'],rig['fB']);sensor=Sensor(d,rig,ts,prior);pose=sensor.query(ts);p30=tuple(a[end] for a in pose)
    _,r0=sensor.query(ts[end]-.008);g=np.stack([np.rint(np.clip(128+12*(cam.transform(a.T@b,[0,0,0],4.)-pm.GRID),0,255)).astype('u1') for a,b in zip(r0,p30[1])])
    _,rc=sensor.query([np.mean(ts[q]) for q in packet]);mp=[cam.transform(a.T@b,[0,0,0],4.) for a,b in zip(rc,p30[1])]
    scorecard={};cost={}
    for dose in (200,50):
        long=np.stack([perturb(L[q].mean(0,dtype='f4'),dose,ids[q[-1]],ride) for q in packet]);short=np.stack([perturb(L[q[-1]],dose/len(q),ids[q[-1]],ride) for q in packet])
        inputs={'integrate':long,'integrate_gyro':np.array([pm.warp(im,m) for im,m in zip(long,mp)]),'short':short}
        for m,v in inputs.items():
            level=dose if m!='short' else dose*len(end)/len(ids)
            a,_,c=full_video(v,cam,p30,g,level,bank)
            scorecard[f'{dose}-{m}']=score(a,target);cost[f'{dose}-{m}']=c
    io.write(out,dict(results=scorecard,timing=cost))
def lane2(args):
    i,ride=args;io.bind(i);torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
    d,rig=io.info(ride);bank=pm.nn.weights(841135,['motion']);prior=io.read(OLD/'prior.json')
    for w in io.read(P/'design.json')[ride][i::4]:simulate(ride,w,d,rig,bank,prior)
if __name__=='__main__':
    with ProcessPoolExecutor(4) as q:list(q.map(lane2,[(i,sys.argv[1]) for i in range(4)]))
