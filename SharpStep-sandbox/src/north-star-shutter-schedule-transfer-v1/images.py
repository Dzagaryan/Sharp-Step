"""Full physical acquisition and frozen POST for two views of each recorded optical path."""
from pathlib import Path
import argparse,os,sys
from concurrent.futures import ProcessPoolExecutor
import cv2,numpy as np
from centers import H,P,D,B,geometry,read,write,render,fast_sharp,draw,frameboard
from render_geometry import R
from timing import exposure,PRIMARY,SECONDARY
sys.path.insert(0,str(P))
sys.modules.pop('measure',None)  # Unambiguous binding of the two archived measure.py modules.
from shared import ports,get_receipt,forecast,subposes,WEIGHTS,sha,prepare,apply
from imaging import kernel,TileNoise,filter_rgb_exact
sys.path.insert(0,str(R/'north-star-common-landmark-depth-map-dev-v1'))
from operators import plane

def work(job):
    s,cpu,dest,pl,engine=job;os.sched_setaffinity(0,{cpu});cv2.setNumThreads(1)
    name=s['clip_id'];f0=s['first_frame'];src=P/'physical'/name
    pkt=get_receipt(src);fr=read(src/'frames.json')['frames'];obs,_=ports(src)
    pos,cent,pp,rr,v=geometry(P,s);v.call=fast_sharp()
    fixture=frameboard(s,pl) if pl[s['family']]['chosen'] else None
    worlds=['natural']+(['board'] if fixture is not None else [])
    banks={u:{} for u in worlds};noise={u:TileNoise(s['scene_seed'],1000,'serial',pin=False) for u in worlds}
    traces=[];payments=[]
    # Only an event's independently published timing is visible to the public clock control.
    table=next(k for k in D['families'] if k['family']==s['family'])
    public={'sim_s':-1.,'packet':{'apply_sim_s':table['apply']}}
    with np.load(P/'images'/(name+'.npz')) as known:
        for i in range(12):
            f=f0+i;c=cent[f];lock=fr[f]['lock_s'];ss=int(fr[f]['ms_S'])
            assert lock==np.floor((c-.02)*200+1e-8)/200
            p1=exposure(f,lock,pkt,PRIMARY);p2=exposure(f,lock,pkt,SECONDARY)
            pub=[exposure(f,lock,public,x) for x in (PRIMARY,SECONDARY)]
            assert [p1,p2]==pub==[PRIMARY[i],SECONDARY[i]]
            tr=dict(id=f,center_s=c,lock_s=lock,received_s=pkt['sim_s'],external_wire_sha=pkt['sha256'],advertised_apply=pkt['packet']['apply_sim_s'],public_apply=public['packet']['apply_sim_s'],
                    S=ss,primary_ms=p1,secondary_ms=p2,public_ms=pub,shutters={},rgb={})
            heads=forecast(obs,c,lock,WEIGHTS,None)
            settings={}
            for w in worlds:settings[w]={}
            for m in sorted(set([2,8,ss,p1,p2])):
                tape,weights=render.quadrature(cent[f:f+1],m,48);sp,sr=pos(tape[0]);ar={}
                if engine=='fused':ar['natural']=kernel(v,sp,sr)
                else:ar['natural']=np.zeros((216,384,3),'f8')
                if fixture is not None:ar['board']=np.zeros((216,384,3),'f8')
                counters=[]
                for p0,r0,ww in zip(sp,sr,weights,strict=True):
                    v.paint(p0,r0)
                    if engine=='explicit':ar['natural']+=v.linear.astype('f8')*ww
                    if fixture is not None:
                        counters.append(draw(v,p0,r0,fixture));ar['board']+=v.linear.astype('f8')*ww
                tr['shutters'][str(m)]=dict(open_s=c-m/2000,close_s=c+m/2000,subposes=len(tape[0]),board_hits=counters)
                for w in worlds:
                    n=noise[w];n.prepare(f,m);raw=n.acquire(ar[w],f,m);ph=filter_rgb_exact(raw,1000,m)
                    settings[w][m]=(raw,ph)
                    if w=='natural' and f'raw_{f}_{m}' in known:
                        np.testing.assert_array_equal(raw,known[f'raw_{f}_{m}']);np.testing.assert_array_equal(ph,known[f'photon_{f}_{m}'])
                    tr['shutters'][str(m)][w+'_raw_sha']=sha(raw);tr['shutters'][str(m)][w+'_linear_sha']=sha(ar[w])
            s8=render.quadrature(cent[f:f+1],8,48)[0][0]-c
            path=subposes(heads,s8);far=prepare(path);near=plane(path,.7)
            for w in worlds:
                cur=settings[w];g={'raw2':cur[2][0],'raw8':cur[8][0],'photon2':cur[2][1],'photon8':cur[8][1],'S':cur[ss][1],
                                    'H8_far':apply(cur[8][1],far),'H8_near':apply(cur[8][1],near),'primary94':cur[p1][1],'secondary68':cur[p2][1]}
                assert sha(cur[pub[0]][1])==sha(g['primary94']) and sha(cur[pub[1]][1])==sha(g['secondary68'])
                tr['rgb'][w]={k:sha(x) for k,x in g.items()}
                for k,x in g.items():banks[w].setdefault(k,[]).append(x)
            traces.append(tr)
    for w in worlds:
        noise[w].close();pp=dest/w;pp.mkdir(exist_ok=True,parents=True);np.savez(pp/(name+'.npz'),**{k:np.stack(v) for k,v in banks[w].items()})
    hist=dest/'traces';hist.mkdir(exist_ok=True,parents=True);write(hist/(name+'.json'),traces)
    return name
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('engine',choices=['fused','explicit']);p.add_argument('--cpus',default='2,4,6,12,14,16,18');v=p.parse_args()
    pl=read(H/'natural/placements.json');cs=list(map(int,v.cpus.split(',')))
    with ProcessPoolExecutor(len(cs)) as ex:
        for n in ex.map(work,[(s,cs[i%len(cs)],v.out.resolve(),pl,v.engine) for i,s in enumerate(D['clips'])]):print(n,flush=True)
