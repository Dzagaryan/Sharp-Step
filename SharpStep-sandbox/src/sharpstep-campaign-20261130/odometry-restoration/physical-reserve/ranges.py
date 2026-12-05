from oracle import *
def supplement(path):
    dest=P/'additional'/path.parent.parent.name/path.parent.name/(path.stem+'.json')
    if dest.exists():return
    with np.load(path) as z:
        clean=z['proxy'];data=[z[f'p{i}'] for i in (0,1)];arr=[stats(a,clean) for a in data]
        inv=z['clean_inverse100'];seen=z['right_visible']
    ranges={'one_three':seen&(inv>100/3)&(inv<=100),'three_eight':seen&(inv>100/8)&(inv<=100/3)}
    ls={}
    for reg,mask in ranges.items():
        moments=[pool(a*mask[...,None],16) for a in arr];w=[weights(v) for v in moments]
        ls[reg]=dict(pixels=int(mask.sum()),cross=[measures(moments[i],w[1-i],16) for i in (0,1)])
    fr=np.stack([pool(a,'frame')[:,0,0] for a in arr])
    io.write(dest,dict(ranges=ls,frame_stats=fr.tolist()))
def lane2(i):
    io.bind(i)
    for view in ('central','full'):
        for ride in ('short','long'):
            for w in io.read(OLD/'design.json')[ride][i::4]:
                path=P/'cache'/ride/view/f"{w['block']}-{w['window']}.npz"
                while not path.exists():time.sleep(.4)
                supplement(path)
if __name__=='__main__':
    with ProcessPoolExecutor(4) as q:list(q.map(lane2,range(4)))
