from oracle import *
def one(path,constant):
    dst=P/'bytes'/path.parent.parent.name/path.parent.name/(path.stem+'.json')
    if dst.exists():return
    with np.load(path) as z:
        a=[z['p0'],z['p1']];target=z['proxy'].astype('f4')
    st=[pool(stats(u,target),16) for u in a];wc=[weights(v) for v in st]
    out={}
    for mode in ('short_constant','oracle_cross16'):
        rr=[]
        for i in range(2):
            u=a[i].astype('f4');w=constant if mode=='short_constant' else np.repeat(np.repeat(wc[1-i],16,axis=1),16,axis=2)[:,:u.shape[2],:u.shape[3]]
            im=u[0]+(u[1]-u[0])*w[...,0,None]+(u[2]-u[0])*w[...,1,None]
            im=np.rint(im).clip(0,255);e=((im-target)**2).sum((1,2,3),dtype='f8');g=((u[0]-target)**2).sum((1,2,3),dtype='f8')
            rr.append(dict(d=float((10*np.log10(g/e)).mean()),s=e.sum(),g=g.sum()))
        out[mode]=rr
    io.write(dst,out)
def lane3(i):
    io.bind(i)
    for view in ('central','full'):
        src=P/'scores'/'short'/view
        while len(list(src.glob('*json')))<24:time.sleep(.4)
        moments=np.sum([io.read(f)['global_sufficient'] for f in src.glob('*json')],axis=(0,1));c=weights(moments)
        for ride in ('short','long'):
            for w in io.read(OLD/'design.json')[ride][i::4]:
                path=P/'cache'/ride/view/f"{w['block']}-{w['window']}.npz"
                while not path.exists():time.sleep(.4)
                one(path,c)
if __name__=='__main__':
    with ProcessPoolExecutor(4) as q:list(q.map(lane3,range(4)))
