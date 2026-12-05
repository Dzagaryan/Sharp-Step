import argparse
from concurrent.futures import ProcessPoolExecutor
import os,sys,json,time
from pathlib import Path
import cv2,numpy as np
from scipy.spatial.transform import Rotation
HERE=Path(__file__).resolve().parent;RUNS=HERE.parent;NAT=RUNS/'north-star-fast-turn-preview-map-transfer-dev-v1';BOARD=RUNS/'north-star-common-landmark-optics-dev-v1'
sys.path.insert(0,str(NAT))
from measure import ServoMotion,P,W,read,write,sha,relative,get_receipt,filter_rgb_exact,follow_tracks
from operator_map import prepare,apply,subposes,forecast
def cvgray(seq):return [cv2.cvtColor(x,cv2.COLOR_RGB2GRAY) for x in seq]
def score(seq,sharp,tr,eligible,ids,steps):
    x=np.stack(seq)[:steps];g=cvgray(x)
    al,err=follow_tracks(g,tr[:steps],2.)
    ans={}
    for k,mask in [('all',eligible),('board',eligible&(ids==7))]:
        e=np.clip(np.nan_to_num(err[-1,mask]/2,nan=2.),0,2);assert len(e)
        ans[k]=dict(n=len(e),epe=float(e.mean(dtype='f8')),retained=int(al[-1,mask].sum()),retention=float(al[-1,mask].mean()))
    d=x.astype('f4')-sharp[:steps];ans['sha']=sha(x)
    for k,a in [('full',d),('crop8',d[:,8:-8,8:-8])]:
        mse=np.mean(np.square(a),axis=(1,2,3),dtype='f8')
        ans[k]=float(np.mean(10*np.log10(255**2/mse)))
    return ans
def work(job):
    clip,cpu,bank,out,tout=job;os.sched_setaffinity(0,{cpu});cv2.setNumThreads(1);name=clip['clip_id'];f=clip['family'];branch=clip['branch']
    archive=read(BOARD/'results.json')['families'][f];old=read(NAT/'scores'/(name+'.json'))
    src=P/'physical'/name
    load=lambda k:np.load(bank/name/(k+'.npy'),mmap_mode='r')
    sharp=load('sharp');depth=load('depth');ids=load('id');raw={m:load('raw'+str(m)) for m in [8,20]}
    photon={m:load('photon'+str(m)) for m in [2,8,20]}
    # Restore all original first-frame candidates and project them on this trajectory.
    mask=np.zeros(depth[0].shape,'u1');mask[9:-9,9:-9]=255;mask[depth[0]>1]=0
    det=cv2.goodFeaturesToTrack(cvgray([sharp[0]])[0],96,.02,6,mask=mask)[:,0];ij=det.round().astype(int)
    z0=depth[0,ij[:,1],ij[:,0]];firstid=ids[0,ij[:,1],ij[:,0]]
    with np.load(src/'shutter-poses.npz') as z:poses={k:z[k] for k in z.files if 'ms8' in k or 'ms20' in k or k.startswith('center_')}
    pos=poses['center_position'][48:60];ro=Rotation.from_quat(poses['center_orientation'][48:60][:,[1,2,3,0]]).as_matrix()
    principal=np.array([191.5,107.5])
    xyz=pos[0]+(np.column_stack((np.ones(len(det)),(principal-det)/276))*z0[:,None])@ro[0].T
    local=np.einsum('tnd,tdk->tnk',xyz[None]-pos[:,None],ro);d=local[:,:,0]
    uv=principal-276*local[:,:,1:]/np.maximum(.1,d[...,None]);x,y=uv.round().astype(int).transpose(2,0,1)
    at=(np.arange(12)[:,None],y.clip(0,215),x.clip(0,383))
    visible=((x>=8)&(x<376)&(y>=8)&(y<208)&(d>.1)&(abs(depth[at]-d)<=.035+.03*d)&(ids[at]==firstid)).all(axis=0)
    use=np.zeros(len(xyz),bool);known=archive['points']
    for v in known:
        j=v['id'];np.testing.assert_allclose(xyz[j],v['xyz_m'],rtol=0,atol=1e-12)
        np.testing.assert_array_equal(det[j],v['pixel_keep']);assert firstid[j]==v['surface_id'] and visible[j];use[j]=True
    truth=uv[:,visible].astype('f4');select=use[visible];tags=firstid[visible]
    assert follow_tracks(cvgray(sharp),truth,2.)[0][-1,select].all()
    pkt=get_receipt(src);frames=read(src/'frames.json')['frames'];port=ServoMotion();point=0
    with np.load(src/'physics/trajectory.npz') as z:clock=z['time_s'];imu=z['imu'][0];q=z['joints'][0];ft=z['contacts_n'][0]
    with np.load(W) as z:weights=dict(z)
    image={k:[] for k in ['S']+[f'{s}{m}' for m in [8,20] for s in ['raw','photon','H','HP','truth']]};timer=[]
    input_sha=[]
    for i in range(48,60):
        j=i-48;fr=frames[i];l=fr['lock_s'];c=fr['center_s']
        while point<len(clock) and clock[point]<=l+1e-10:
            k=point;port.telemetry(clock[k],imu[k,:3],imu[k,3:],q[k,:12],q[k,12:],ft[k]);point+=1
        image['S'].append(photon[fr['ms_S']][j])
        input_sha.append([sha(sharp[j]),sha(depth[j]),sha(ids[j])]+[sha(raw[m][j]) for m in (8,20)])
        for m in (8,20):
            key=str(m);off=poses['times_ms'+key][i]-c;gold=relative(poses,m,i)
            image['raw'+key].append(raw[m][j]);image['photon'+key].append(photon[m][j])
            ops=['H','HP','truth'];ops=ops[j%3:]+ops[:j%3]
            for mode in ops:
                begin=time.perf_counter_ns()
                tr=gold if mode=='truth' else subposes(forecast(port,c,l,weights,pkt if mode=='HP' else None),off)
                maps=prepare(tr);end=time.perf_counter_ns()
                clean=filter_rgb_exact(raw[m][j],1000,m);result=apply(clean,maps);fin=time.perf_counter_ns()
                assert sha(tr)==old['frames'][j]['exposure'][key]['outputs'][mode]['pose'];np.testing.assert_array_equal(clean,photon[m][j])
                image[mode+key].append(result);timer.append(dict(frame=i,ms=m,arm=mode,pre_ms=(end-begin)*1e-6,post_ms=(fin-end)*1e-6))
    metrics={p:{m:score(seq,sharp,truth,select,tags,n) for m,seq in image.items()} for p,n in [('full',12),('early',2)]}
    prev=archive['routes'][branch]
    for m in ['raw8','raw20','photon8','photon20','S']:
        x=metrics['full'][m]
        for k,v in [('all','common'),('board','board')]:
            orig=prev['groups'][v][m]
            assert abs(x[k]['epe']-orig['epe'])<=1e-10 and x[k]['retained']==orig['retained'] and x[k]['n']==orig['eligible']
        assert abs(x['full']-prev['photo'][m]['full'])<=1e-10 and abs(x['crop8']-prev['photo'][m]['crop8'])<=1e-10
    out.mkdir(exist_ok=True,parents=True);tout.mkdir(exist_ok=True,parents=True)
    write(out/(name+'.json'),dict(clip=name,family=f,branch=branch,metrics=metrics,input_sha=input_sha,points=[v['id'] for v in known]))
    write(tout/(name+'.json'),timer)
    return name
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('bank',type=Path);a.add_argument('out',type=Path);a.add_argument('times',type=Path);a.add_argument('--cpus',default='23,25');p=a.parse_args()
    cpus=list(map(int,p.cpus.split(',')));clips=read(P/'design.json')['clips']
    with ProcessPoolExecutor(len(cpus)) as pool:
        for value in pool.map(work,[(c,cpus[i%len(cpus)],p.bank,p.out,p.times) for i,c in enumerate(clips)]):print(value,flush=True)
