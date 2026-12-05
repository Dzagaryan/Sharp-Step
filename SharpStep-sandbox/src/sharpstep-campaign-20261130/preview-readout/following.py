from concurrent.futures import ProcessPoolExecutor
import os
import sys
import numpy as np
from sample import H,phase,save,read,view,pose_query,images,grid
from authority import score_pt
from observations import mirror_at,rays
from controller import angular,measured_rotation
from matcher import full_lk,outcome
from summary import est
def worker(job):
    core,which,items,src=job;os.sched_setaffinity(0,{core});out=H/which/'following';out.mkdir(exist_ok=True)
    for s in items:
        k=s['clip_id'];dest=out/(k+'.npz')
        if dest.exists():continue
        p=src/k/'zero'
        with np.load(p/'physics/trajectory.npz') as z:
            t=z['time_s'];gyro=z['imu'][0,:,:3];q=pose_query(t,z['camera_position_m'][0],z['camera_orientation_wxyz'][0])
        with np.load(H/which/'frames'/(k+'.npz')) as zz:
            first=int(zz['first']);j=int(zz['goal']);u=zz['track'][1:2];latest=zz['track'][-1:];old=zz['track'][-2:-1]
        a=grid();b=s['packet']['apply_sim_s'];cam=view(s,q,b)
        pp,rr=q(a[first+1:first+2]);cam.paint(pp[0],rr[0]);world=(rays(u)*mirror_at(cam.depth,u)[:,None])@rr[0].T+pp[0]
        fid=j+1;new=images(cam,q,a[fid],fid,s['scene_seed']+411223);target,vis=score_pt(world,cam,q,a[fid]);stop=a[fid]+.004
        last2=measured_rotation(t,gyro,a[j-2],a[j-1],stop);err=latest[0]-angular(last2,old)[0]
        base=angular(measured_rotation(t,gyro,a[j-1],a[fid],stop),latest)[0]+2*err
        current=measured_rotation(t,gyro,a[j],a[fid],stop)
        np.savez_compressed(dest,frame=new,truth=target[0],visible=vis[0],baseline=base,rotation=current,err=err,center=a[fid])
def report(which):
    rows=read(H/which/'traces.json');sparse=read(H/which/'sparse.json');op=read(H/'dev/operating.json');raw=[]
    for r in rows:
        k=r['key']
        with np.load(H/which/'frames'/(k+'.npz')) as z:prev=z['frames'][-2];pt=z['track'][-1]
        with np.load(H/which/'following'/(k+'.npz')) as z:future,truth,vis,base,rotation,e=[z[i] for i in ('frame','truth','visible','baseline','rotation','err')]
        for clk in ('prev_close','frame_start','lead55'):
            values={}
            for mode in ('no_intermediate','sensor_strip','plan_strip','plan_box','three_prior','sparse','full_lk'):
                if mode=='no_intermediate':accepted=False
                else:
                    hit=sparse[k] if mode=='sparse' else r['hits'][clk][mode];th=op['sparse' if mode=='sparse' else 'common']
                    issued=outcome(hit,np.array(r['truth']),r['visible'],r['good'],*th);accepted=not issued['missing']
                init=angular(rotation,np.array([hit['uv']]))[0]+e if accepted else base
                answer=full_lk(prev,future,pt,init)
                final=outcome(answer,truth,vis,r['good'],.0,.0)
                values[mode]=dict(used=bool(accepted),actual=answer['uv'],**final)
            raw.append(dict(key=k,family=r['family'],clock=clk,result=values,truth=truth.tolist()))
    table={};fams=sorted({r['family'] for r in raw})
    for clk in ('prev_close','frame_start','lead55'):
        a=[r for r in raw if r['clock']==clk];res={}
        for mode in a[0]['result']:
            vals=[r['result'][mode] for r in a]
            dif=[100*np.mean([q['result'][mode]['correct']-q['result']['no_intermediate']['correct'] for q in a if q['family']==f]) for f in fams]
            res[mode]=dict(correct=sum(v['correct'] for v in vals),wrong=sum(v['wrong'] for v in vals),miss=sum(v['missing'] for v in vals),loss=np.mean([v['error'] for v in vals]),
                gain_vs_no_intermediate_pp=est(dif),accepted_before=sum(v['used'] for v in vals))
        table[clk]=res
    save(H/which/'following.json',dict(summary=table,raw=raw))
if __name__=='__main__':
    which=sys.argv[1];d,src=phase(which);cores=[2,4,6,7]
    with ProcessPoolExecutor(4) as ex:list(ex.map(worker,[(c,which,d['clips'][i::4],src) for i,c in enumerate(cores)]))
    report(which)
