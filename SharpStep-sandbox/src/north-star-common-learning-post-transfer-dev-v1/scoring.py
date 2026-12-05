"""Independent offline scoring; inputs here may include true geometry, unlike inference."""
from pathlib import Path
import sys,os,argparse,json
import numpy as np,cv2
from scipy.spatial.transform import Rotation
D=Path(__file__).resolve().parent;R=D.parent;B=R/'north-star-common-landmark-optics-dev-v1';N=R/'north-star-fast-turn-preview-optics-dev-v1';P=R/'north-star-fast-turn-preview-physics-dev-v1';M=R/'north-star-fast-turn-preview-map-transfer-dev-v1';C=R/'north-star-common-landmark-preview-map-dev-v1'
sys.path[:0]=[str(R/'north-star-common-landmark-command-only-dev-v1'),str(M),str(C)]
from assess import establish
from measure import read,write,sha,reference_tracks,follow_tracks
from score import cvgray

def evaluate(rows,xyz,mask,sharp,panel,k):
    sq=(rows.astype('f4')-sharp)**2;a={}
    if k!='sharp':
        for q,data in [('full',sq),('crop8',sq[:,8:-8,8:-8])]:
            mse=data.mean(axis=(1,2,3),dtype=np.float64);a[q]=float(np.mean(10*np.log10(255**2/mse)))
        a['panel']=None if panel is None else float(np.mean([10*np.log10(255**2/ss[mm==7].mean(dtype='f8')) for ss,mm in zip(sq,panel)]))
    else:a.update(full=None,crop8=None,panel=None)
    a['rgb_sha']=sha(rows);a['n']=int(mask.sum())
    if a['n']:
        live,err=follow_tracks(cvgray(rows),xyz,2.);ep=np.clip(np.nan_to_num(err[-1,mask]/2,nan=2.),0.,2.)
        a.update(epe=float(ep.mean(dtype='f8')),retention=float(live[-1,mask].mean()),retained=int(live[-1,mask].sum()))
    else:a.update(epe=None,retention=None,retained=0)
    return a
def case(spec,stage,target,with_deep,rerendered):
    name=spec['clip_id'];root=P/'physical'/name;previous=read((C if stage=='board' else M)/'scores'/(name+'.json'))
    with np.load(root/'shutter-poses.npz') as z:pos=z['center_position'][48:60];quat=z['center_orientation'][48:60]
    rot=Rotation.from_quat(quat[:,[1,2,3,0]]).as_matrix()
    bank=B if stage=='board' else N
    path=(bank/'repeat' if rerendered else bank)/'images'/name
    def load(k):
        arr=np.load(path/(k+'.npy'),mmap_mode='r');return arr if stage=='board' else arr[48:60]
    sharp=load('sharp');depth=load('depth')
    if stage=='board':
        panel=load('id');points=read(B/'results.json')['families'][spec['family']]['points']
        tr,mask,tags=establish(sharp,depth,panel,pos,quat,points)
    else:
        panel=None;g=cvgray(sharp);tr,det,_=reference_tracks(g[0],depth,pos,rot,max_depth=1)
        mask=follow_tracks(g,tr,2.)[0][-1] if tr.shape[1] else np.zeros(0,'?')
        assert int(mask.sum())==previous['full']['eligible']
    metrics={'sharp':evaluate(sharp,tr,mask,sharp,panel,'sharp')};chg={}; cost={}
    for ms in (8,20):
        n=name+'_'+stage+'_'+str(ms);arrays={'raw':load('raw'+str(ms)),'photon':load('photon'+str(ms))};meta=read(D/'geom'/(n+'.json'))['frames']
        for a in ('R','H','HP','J'):
            arr=np.load(D/'geom'/(n+'_'+a+'.npy'),mmap_mode='r');assert all(sha(v)==rr['outputs'][a]['rgb'] and sha(src)==rr['raw'] for v,rr,src in zip(arr,meta,arrays['raw']))
            arrays['Geom'+a]=arr;cost['Geom'+a+str(ms)]=[k['outputs'][a]['digital_ms'] for k in meta]
        if with_deep:
            dm=read(D/'deep'/(n+'.json'))['frames'];db=np.load(D/'deep'/(n+'.npy'),mmap_mode='r')
            assert all(sha(src)==v['src'] and sha(post)==v['rgb'] for v,src,post in zip(dm,arrays['raw'],db));arrays['DeepBlind']=db
            cost['DeepBlind'+str(ms)]=[k['digital_ms'] for k in dm]
        for a,seq in arrays.items():
            key=a+str(ms);obj=evaluate(seq,tr,mask,sharp,panel,key);metrics[key]=obj
            if a in ('raw','photon'):
                if stage=='board':
                    prev=previous['metrics']['full'][key];assert obj['n']==prev['all']['n'] and abs(prev['all']['epe']-obj['epe'])<1e-10
                    f,cr=prev['full'],prev['crop8']
                else:
                    prev=previous['full']['methods'][key];f,cr=prev['full']['mean_db'],prev['crop8']['mean_db']
                    assert (prev['common'] is None and obj['epe'] is None) or abs(prev['common']['epe']-obj['epe'])<1e-10
                assert abs(f-obj['full'])<1e-10 and abs(cr-obj['crop8'])<1e-10
            else:
                dif=abs(seq.astype('i2')-arrays['raw']);chg[key]=dict(components=dif.size,changed=int(np.count_nonzero(dif)),sum_abs=int(dif.sum()),maximum=int(dif.max()))
        for a in ('R','H','J'):
            ref=arrays['Geom'+a];ep=arrays['GeomHP'];chg['HP_to_'+a+str(ms)]=dict(components=ep.size,changed=int(np.count_nonzero(ep!=ref)),frames_changed=sum(bool(np.any(xx!=yy)) for xx,yy in zip(ep,ref)))
    write(target/(name+'_'+stage+'.json'),dict(clip=name,family=spec['family'],stage=stage,frames=12,support=int(mask.sum()),metrics=metrics,changes=chg,timing=cost))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('output',type=Path);a.add_argument('--deep',action='store_true');a.add_argument('--rerendered',action='store_true');a.add_argument('--cpu',type=int,default=23);p=a.parse_args();os.sched_setaffinity(0,{p.cpu});cv2.setNumThreads(1);p.output.mkdir(exist_ok=True)
    for spec in read(P/'design.json')['clips']:
        for stage in ('board','natural'):case(spec,stage,p.output,p.deep,p.rerendered)
