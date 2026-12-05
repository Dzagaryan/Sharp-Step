from pathlib import Path
from time import perf_counter_ns
import argparse,os,sys
import cv2,numpy as np
from tracker import PointTracker
D=Path(__file__).resolve().parent;R=D.parent;B=R/'north-star-common-landmark-optics-dev-v1';P=R/'north-star-fast-turn-preview-physics-dev-v1';CAP=R/'north-star-shutter-schedule-capacity-dev-v1'
sys.path.insert(0,str(R/'north-star-common-landmark-command-only-dev-v1'))
from assess import cvgray,follow_tracks,read,write,sha,establish
STREAMS=('sharp','raw8','photon8','S','P','T68','T94')
def perform(gray,queries,affine):
    beg=perf_counter_ns();tracker=PointTracker(gray[0],queries,affine);init=(perf_counter_ns()-beg)*1e-6
    xyz=[];valid=[];labels=[];times=[]
    for image in gray[1:]:
        beg=perf_counter_ns();x,y,z=tracker.advance(image);e=perf_counter_ns()
        xyz.append(x);valid.append(y);labels.append(z);times.append((e-beg)*1e-6)
    return np.stack(xyz),np.stack(valid),np.stack(labels),[init,*times]
def grade(path,valid,true):
    err=np.linalg.norm(path-true[1:],axis=-1);history=valid&(err<=1.5);al=np.logical_and.accumulate(history,axis=0)
    capped=np.where(valid,np.minimum(2.,err/2),2.);return capped,al
def work(spec,bank,out,tim):
    clip=spec['clip_id'];fam=spec['family'];branch=spec['branch'];b=bank/clip;known=read(B/'results.json')['families'][fam];anchors=sorted(known['points'],key=lambda p:p['id'])
    readimg=lambda k:np.load(b/(k+'.npy'),mmap_mode='r');sharp=readimg('sharp');dep=readimg('depth');idmap=readimg('id')
    with np.load(P/'physical'/clip/'shutter-poses.npz') as z:pos=z['center_position'][48:60];q=z['center_orientation'][48:60]
    alltr,selected,tags=establish(sharp,dep,idmap,pos,q,anchors);truth=alltr[:,selected];panel=tags[selected]==7
    query=np.array([v['pixel_keep'] for v in anchors],dtype='f4')
    np.testing.assert_allclose(query,truth[0],atol=1e-5,rtol=0)
    # No geometry/ID enters PointTracker. The external query is the original supplied two-dimensional pixel.
    frames=read(P/'physical'/clip/'frames.json')['frames'][48:60];schedules={a:[v['ms_'+a] for v in frames] for a in ('S','P')}
    schedules.update(T68=[2]*9+[10,20,20],T94=[10,10]+[2]*7+[20]*3)
    for k in ('S','P'):assert schedules[k]==known['routes'][branch]['exposure_'+k]
    rgb={'sharp':sharp,'raw8':readimg('raw8'),'photon8':readimg('photon8')};photos={m:readimg('photon'+str(m)) for m in (2,8,10,20)}
    for k,seq in schedules.items():rgb[k]=np.stack([photos[m][j] for j,m in enumerate(seq)])
    outm={};times={};probes=[]
    for s,images in rgb.items():
        gray=cvgray(images);colors=[sha(x) for x in images];dif=(images.astype('f4')-sharp)**2
        photo=None if s=='sharp' else {k:float(np.mean(10*np.log10(255**2/v.mean(axis=(1,2,3),dtype='f8')))) for k,v in [('full',dif),('crop8',dif[:,8:-8,8:-8])]}
        modes={};tm={}
        for aff in (False,True):
            m='local_affine' if aff else 'original_LK';xy,v,labels,elapsed=perform(gray,query,aff);capped,alive=grade(xy,v,truth)
            if not aff:
                la,er=follow_tracks(gray,alltr,2.);ap=np.clip(np.nan_to_num(er[:,selected]/2,nan=2.),0,2)
                np.testing.assert_array_equal(ap,capped);np.testing.assert_array_equal(la[:,selected],alive)
            else:
                # Row-wise invariance versus single query and a reordered batch containing off-task decoys.
                for j in sorted(set([0,len(query)//2,len(query)-1])):
                    q0=query[j:j+1];qmany=np.vstack(([[32,32]],query[::-1],q0,[[350,180]])).astype('f4')
                    for queries,choose in [(q0,0),(qmany,len(qmany)-2)]:
                        x1,v1,t1,_=perform(gray,queries,True)
                        np.testing.assert_array_equal(x1[:,choose],xy[:,j]);np.testing.assert_array_equal(v1[:,choose],v[:,j]);np.testing.assert_array_equal(t1[:,choose],labels[:,j])
                    probes.append([s,anchors[j]['id']])
                partial=perform(gray[:7]+[255-im for im in gray[7:]],query,True)
                np.testing.assert_array_equal(partial[0][:6],xy[:6]);np.testing.assert_array_equal(partial[1][:6],v[:6]);np.testing.assert_array_equal(partial[2][:6],labels[:6])
            metrics={}
            for mask,k in [(np.ones(len(query),bool),'all'),(panel,'panel')]:
                metrics[k]=dict(n=int(mask.sum()),epe=float(capped[-1,mask].mean(dtype='f8')),retention=float(alive[-1,mask].mean()),retained=int(alive[-1,mask].sum()),
                                mean_step_epe=float(capped[:,mask].mean(dtype='f8')),lost=int((~v[-1,mask]).sum()),fallback=int(np.sum(labels[:,mask]=='lk')),affine=int(np.sum(labels[:,mask]=='affine')),lost_steps=int(np.sum(labels[:,mask]=='lost')))
            modes[m]=dict(metrics=metrics,track_xy=xy.tolist(),labels=labels.tolist(),alive=alive.tolist(),capped_errors=capped.tolist());tm[m]=elapsed
            if not aff:
                src=known['routes'][branch]
                if s in ('sharp','raw8','photon8','S','P'):
                    pp=src['groups']['common'][s];np.testing.assert_allclose([metrics['all']['epe'],metrics['all']['retention']],[pp['epe'],pp['retention']],atol=1e-10,rtol=0)
                else:
                    ix=2013 if s=='T68' else 732;z=np.load(CAP/'scores'/(clip+'.npy'))[ix];np.testing.assert_allclose([metrics['all']['epe'],metrics['all']['retention'],photo['full'],photo['crop8']],z[:4],rtol=0,atol=1e-10)
        outm[s]=dict(methods=modes,RGB_sha=colors,PSNR=photo,schedule=schedules.get(s,[8]*12 if s!='sharp' else None));times[s]=tm
    write(out/(clip+'.json'),dict(clip=clip,family=fam,targets=[dict(id=p['id'],xy0=p['pixel_keep']) for p in anchors],cases=outm,probes=probes));write(tim/(clip+'.json'),times)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('bank',type=Path);a.add_argument('out',type=Path);a.add_argument('tim',type=Path);a.add_argument('--cpu',type=int,default=23);x=a.parse_args();os.sched_setaffinity(0,{x.cpu});cv2.setNumThreads(1);x.out.mkdir(exist_ok=True);x.tim.mkdir(exist_ok=True)
    for spec in read(P/'design.json')['clips']:work(spec,x.bank,x.out,x.tim);print(spec['clip_id'],flush=True)
