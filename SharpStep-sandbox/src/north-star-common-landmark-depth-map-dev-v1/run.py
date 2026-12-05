import os,sys,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse
import cv2,numpy as np
from scipy.spatial.transform import Rotation
from operators import plane,dense,rt,pixel_project,visible,D
R=D.parent;C=R/'north-star-common-landmark-preview-map-dev-v1';B=R/'north-star-common-landmark-optics-dev-v1';N=R/'north-star-fast-turn-preview-map-transfer-dev-v1'
sys.path[:0]=[str(R/'north-star-common-landmark-command-only-dev-v1'),str(B),str(C),str(N)]
from assess import establish
from score import score
from measure import P,W,read,write,sha,relative,ServoMotion,get_receipt,filter_rgb_exact
from operator_map import subposes,forecast,prepare,apply
from scene import geometry,draw,plane_record,fast_sharp
def maskeval(images,sharp,ids,n):
    terms=[]
    for im,sh,mask in zip(images[:n],sharp[:n],ids[:n]):
        mse=np.square(im[mask==7].astype('f8')-sh[mask==7]).mean();terms.append(float(10*np.log10(255**2/mse)))
    return float(np.mean(terms))
def work(job):
    spec,bank,out,timer,cpu=job;os.sched_setaffinity(0,{cpu});cv2.setNumThreads(1);case=spec['clip_id'];family=spec['family'];root=P/'physical'/case
    load=lambda k:np.load(bank/case/(k+'.npy'),mmap_mode='r')
    sharp,depth,ids=map(load,('sharp','depth','id'));raw={m:load('raw'+str(m)) for m in (8,20)};post={m:load('photon'+str(m)) for m in (2,8,20)}
    refs=read(B/'results.json')['families'][family]['points'];world=np.array([p['xyz_m'] for p in refs]);surfid=np.array([p['surface_id'] for p in refs]);poses=dict(np.load(root/'shutter-poses.npz'))
    pp=poses['center_position'];rr=Rotation.from_quat(poses['center_orientation'][:,[1,2,3,0]]).as_matrix()
    tr,use,tags=establish(sharp,depth,ids,pp[48:60],poses['center_orientation'][48:60],refs);old=read(C/'scores'/(case+'.json'));nat=read(N/'scores'/(case+'.json'))
    _,_,_,_,view=geometry(P,spec);view.call=fast_sharp();board=plane_record(family);fdata=read(root/'frames.json')['frames'];pkt=get_receipt(root)
    with np.load(root/'physics/trajectory.npz') as s:ts=s['time_s'];imu=s['imu'][0];joint=s['joints'][0];force=s['contacts_n'][0]
    with np.load(W) as s:weight=dict(s)
    sensor=ServoMotion();cur=0
    images={};tlog=[];profiles=[];control={'raw8':raw[8],'photon8':post[8],'S':np.stack([post[fdata[f]['ms_S']][f-48] for f in range(48,60)])}
    for j,f in enumerate(range(48,60)):
        c=fdata[f]['center_s'];l=fdata[f]['lock_s']
        while cur<len(ts) and ts[cur]<=l+1e-10:
            i=cur;sensor.telemetry(ts[i],imu[i,:3],imu[i,3:],joint[i,:12],joint[i,12:],force[i]);cur+=1
        z=depth[j];id0=ids[j];assert np.isfinite(z).all() and (z>0).all()
        local=(world-pp[f])@rr[f];dpoint=local[:,0];pix=np.array([191.5,107.5])-276*local[:,1:]/dpoint[:,None];intpix=np.rint(pix).astype(int)
        ray=local/dpoint[:,None]
        assert (id0[intpix[:,1],intpix[:,0]]==surfid).all()
        for ms in (8,20):
            off=poses['times_ms'+str(ms)][f]-c;gold=relative(poses,ms,f);rot,pos=rt(gold);subrots=Rotation.from_quat(poses['orientation_ms'+str(ms)][f][:,[1,2,3,0]]).as_matrix()
            subpositions=poses['position_ms'+str(ms)][f];sub_local=(world[None]-subpositions[:,None])@subrots
            truth_uv=np.array([191.5,107.5])-276*sub_local[:,:,1:]/sub_local[:,:,:1]
            np.testing.assert_allclose(pixel_project(local,gold)[0],truth_uv,rtol=0,atol=5e-12)
            mask=np.empty((48,216,384),'u1');pointok=[]
            beg=time.perf_counter_ns()
            for i in range(48):
                view.paint(subpositions[i],subrots[i]);draw(view,subpositions[i],subrots[i],board)
                visible(z,id0,rot[i],pos[i],view,mask[i])
                xx,yy=np.rint(truth_uv[i]).astype(int).T
                ok=(xx>=0)&(xx<384)&(yy>=0)&(yy<216);xx=xx.clip(0,383);yy=yy.clip(0,215)
                dm=sub_local[i,:,0];ok &= (view.ids[yy,xx]==surfid)&(abs(view.depth[yy,xx]-dm)<=.035+.03*dm)
                pointok.append(ok)
                if i in (0,24,47):
                    yy0,xx0=np.mgrid[3:216:13,5:384:17];ds=z[yy0,xx0]
                    test=np.stack((ds,(191.5-xx0)/276*ds,(107.5-yy0)/276*ds),axis=-1)
                    local2=(test-pos[i])@rot[i];uv=np.array([191.5,107.5])-276*local2[...,1:]/local2[...,:1]
                    x2,y2=np.rint(uv).astype(int).transpose(2,0,1);dm=local2[...,0]
                    ok2=(dm>0)&(x2>=0)&(x2<384)&(y2>=0)&(y2<216)
                    x2=x2.clip(0,383);y2=y2.clip(0,215)
                    ok2 &= (view.ids[y2,x2]==id0[yy0,xx0])&(abs(view.depth[y2,x2]-dm)<=.035+.03*dm)
                    np.testing.assert_array_equal(mask[i,yy0,xx0],ok2)
            tlog.append(dict(frame=f,ms=ms,mode='ground_truth_visibility',total_ms=(time.perf_counter_ns()-beg)*1e-6))
            pointok=np.stack(pointok);proj={};depth_real=z[intpix[:,1],intpix[:,0]]
            p=dict(frame=f,ms=ms,valid_pixel_subposes=int(mask.sum()),all_pixel_subposes=mask.size,point_subposes=pointok.size,point_visible=int(pointok.sum()),
                   board_pixel_subposes=int((id0==7).sum()*48),board_visible=int(mask[:,id0==7].sum()),min_anchor_z=float(dpoint.min()),max_anchor_z=float(dpoint.max()),projections=proj)
            profiles.append(p)
            for arm in ('H','HP','O'):
                path=gold if arm=='O' else subposes(forecast(sensor,c,l,weight,pkt if arm=='HP' else None),off)
                witness='truth' if arm=='O' else arm
                assert sha(path)==nat['frames'][j]['exposure'][str(ms)]['outputs'][witness]['pose']
                proj[arm]={}
                for key,zz in [('1.5',1.5),('0.7',.7),('centerZ',depth_real),('trueXYZ',dpoint)]:
                    pts=ray*(zz[:,None] if isinstance(zz,np.ndarray) else zz);err=np.square((pixel_project(pts,path)[0]-truth_uv)/2).sum(-1)
                    proj[arm][key]=dict(eligible=float(err[pointok].mean()),all=float(err.mean()))
                beg=time.perf_counter_ns();base=prepare(path);b1=time.perf_counter_ns();near=plane(path,.7);b2=time.perf_counter_ns();dd,occ=dense(z,path,mask);b3=time.perf_counter_ns()
                if j==0 and ms==8 and arm=='O':
                    for left,right in zip(base,plane(path,1.5)):
                        for a,b in zip(left,right):np.testing.assert_array_equal(a,b)
                tlog.append(dict(frame=f,ms=ms,mode=arm,base_ms=(b1-beg)*1e-6,near_ms=(b2-b1)*1e-6,dense_pair_ms=(b3-b2)*1e-6))
                for key,maps in [('far',base),('near',near),('Z',dd),('Zvis',occ)]:
                    start=time.perf_counter_ns();den=filter_rgb_exact(raw[ms][j],1000,ms);im=apply(den,maps);elapsed=(time.perf_counter_ns()-start)*1e-6
                    np.testing.assert_array_equal(den,post[ms][j])
                    label=arm+str(ms)+'_'+key;images.setdefault(label,[]).append(im)
                    tlog.append(dict(frame=f,ms=ms,mode=label,post_ms=elapsed))
    allseq={**control,**images};metric={}
    for period,n in [('full',12),('early',2)]:
        outstat={}
        for label,seq in allseq.items():
            m=score(seq,sharp,tr,use,tags,n);m['panel_psnr']=maskeval(seq,sharp,ids,n);outstat[label]=m
            if label in control or label.endswith('_far'):
                oldtag=label.split('_')[0].replace('O','truth');orig=old['metrics'][period][oldtag]
                assert all(orig[k]==m[k] for k in orig)
        metric[period]=outstat
    write(out/(case+'.json'),dict(clip=case,family=family,metrics=metric,profiles=profiles));write(timer/(case+'.json'),tlog);return case
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('bank',type=Path);a.add_argument('out',type=Path);a.add_argument('timer',type=Path);a.add_argument('--cpus',default='23,25');p=a.parse_args()
    for d in [p.out,p.timer]:d.mkdir(parents=True,exist_ok=True)
    cpu=[int(x) for x in p.cpus.split(',')]
    with ProcessPoolExecutor(len(cpu)) as pool:
        for n in pool.map(work,[(s,p.bank,p.out,p.timer,cpu[i%len(cpu)]) for i,s in enumerate(read(P/'design.json')['clips'])]):print(n,flush=True)
