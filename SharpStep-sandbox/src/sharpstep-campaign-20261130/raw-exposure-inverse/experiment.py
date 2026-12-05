"""DEV menu or frozen evaluation on world-level blocks with a common causal prior."""
from concurrent.futures import ProcessPoolExecutor
import argparse
from scene import *
from raw_model import scores

def metrics(frames,lab,tracks):
    rgb=np.asarray(frames);mse=np.square(rgb.astype('f4')-lab['sharp']).mean((1,2,3))
    row=dict(db=float(np.mean(10*np.log10(255**2/mse))),mse=float(np.mean(mse)))
    if tracks:
        mt=fx.iv.ev.previous.measure_trajectories([cv2.cvtColor(a,cv2.COLOR_RGB2GRAY) for a in rgb],lab['truth'],int(lab['n_all']))
        row.update(epe=mt['standard']['all']['epe'],ret=mt['standard']['all']['ret'],gaussian=mt['gaussian']['all']['epe'])
    return row

def window(root,case,start,inst,net,post,sel):
    key=case['clip_id'];l,ms=50,20
    raw,ts,lab=fx.unpack(root,key,start,l);linear=fx.iv.corrected(raw);r8=to8(linear)
    _,aware=fx.iv.stream(r8,l,ms);guide=aware[...,3:6].copy()
    with torch.inference_mode():base=fx.iv.ev.output(net,aware,l,ms,'video')
    result={'base':base,**light_posts(base,guide,ts,ms,post)}
    maps=visual_maps(guide,'gyro',ts,inst[-1],ms)
    corr=corrections(base,r8,aware[...,:3].copy(),guide,maps,None,l,ms)
    result['raw-past']=to8(base+corr['samples_past']*.25);result['rgb-past']=to8(base+corr['interpolated']*.25)
    del corr,aware
    blur,depth,pos,rot,aud=fields(inst,ts,ms,guide)
    truemaps={};valid={}
    for j in range(len(base)):
        for k in range(max(j-3,0),j):
            for a,b in ((j,k),(k,j)):truemaps[a,b],valid[a,b]=project(pos,rot,depth,a,b)
    cleanpath=root/'blur-attribution/captures'/key/f'{start}.npz'
    clean=None
    if cleanpath.exists():
        with np.load(cleanpath) as cl:clean=fx.iv.corrected(cl['motion_clean_50'])
    diag={k:[] for k in MODES};curves={};visible=[]
    for j,x0u in enumerate(base):
        x0=np.ascontiguousarray(x0u,'f4');gt=lab['sharp'][j];slide=list(range(max(0,j-3),j+1))
        obs=linear[slide];ordinary=np.stack([weighted(j,k,guide,raw,maps,ms,l) for k in slide])
        ow=np.stack([weighted(j,k,guide,raw,truemaps,ms,l,valid) for k in slide])
        visible.append([float(np.mean(ordinary[-1]>0)),float(np.mean(ow[:-1]>0)) if len(ow)>1 else 1.])
        for method in [*MODES,'bothoracle']:
            isfull=method=='bothoracle';sf=blur['oracle' if isfull else method];mm=truemaps if isfull else maps
            geometry=[Map(384,216,None if k==j else mm[k,j],sf[k]) for k in slide]
            w=ow if isfull else ordinary
            for count,inds in [('one',slice(-1,None)),('four',slice(None))]:
                if count=='one' and isfull:continue
                n=f'{count}/{method}'
                if count=='one':
                    z=geometry[-1].forward(gt)
                    footprint=0. if sf[j] is None else float(np.mean(np.linalg.norm(sf[j][-1]-sf[j][0],axis=2)))
                    mask=(raw[j]>0)&(raw[j]<4095)
                    diag[method].append([float(np.mean((z[mask]-linear[j][mask])**2)),float(np.mean((z[mask]-clean[j][mask])**2)) if clean is not None else None,footprint])
                idx=sel['index'][n] if sel else None
                if idx==0:output=x0u
                else:
                    d=solve(geometry[inds],x0,obs[inds],w[inds])
                    if sel:output=to8(x0+d[(idx-1)//3]*SCALES[(idx-1)%3])
                    else:
                        v=scores(x0,gt,d)
                        err=np.mean(np.square(x0-gt))
                        curves.setdefault(n,[]).append([float(10*np.log10(255**2/err)),*v.tolist()])
                if sel:result.setdefault(n,[]).append(output)
            for g in geometry:g.close()
    return dict(result={k:metrics(frames,lab,sel is not None) for k,frames in result.items()},curves={k:np.mean(v,axis=0).tolist() for k,v in curves.items()},
                geometry={k:[None if row[0] is None else float(np.mean(row)) for row in zip(*v)] for k,v in diag.items()},effective=np.mean(visible,axis=0).tolist(),cutoffs=aud,anchors=int(lab['n_all']))

def job(args):
    groups,stage,core=args;os.sched_setaffinity(0,{core});cv2.setNumThreads(1);torch.set_num_threads(1)
    root=BASE/('cfa-independent' if stage!='test' else 'mosaic-fusion/confirm')
    net=fx.iv.load_small()['cfa'];post=post_weights();sel=rd(D/'selection.json') if stage!='dev' else None
    for case in groups:
        key=case['clip_id'];inst=make_inst(root,case)
        for start in (38,98):
            target=D/stage/key/f'{start}.json'
            if target.is_file():continue
            t=time.perf_counter();r=window(root,case,start,inst,net,post,sel);r['elapsed']=round(time.perf_counter()-t,3)
            wr(target,r);print(stage,key,start,r['elapsed'],flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['dev','val','test']);ap.add_argument('--ids',nargs='*',type=int);ap.add_argument('--cores',nargs='+',type=int,default=[1,3,5,7,30,31]);arg=ap.parse_args()
    stage=arg.stage;root=BASE/('cfa-independent' if stage!='test' else 'mosaic-fusion/confirm')
    limit={'dev':range(1,21),'val':range(21,31),'test':range(1,46)}[stage]
    if stage=='test':assert (D/'TEST-RELEASE.md').is_file()
    ids=arg.ids or limit;assert set(ids)<=set(limit)
    cases=[v for v in rd(root/'design.json')['clips'] if int(v['clip_id']) in ids]
    with ProcessPoolExecutor(len(arg.cores)) as pool:
        list(pool.map(job,[(cases[i::len(arg.cores)],stage,c) for i,c in enumerate(arg.cores)]))
