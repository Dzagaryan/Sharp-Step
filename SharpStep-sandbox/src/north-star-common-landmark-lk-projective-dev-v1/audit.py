from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse,ctypes,json,os,sys
import cv2,numpy as np
from scipy.spatial.transform import Rotation
D=Path(__file__).resolve().parent;R=D.parent;B=R/'north-star-common-landmark-optics-dev-v1';P=R/'north-star-fast-turn-preview-physics-dev-v1'
sys.path[:0]=[str(R/'north-star-common-landmark-command-only-dev-v1'),str(B)]
from assess import establish,follow_tracks,cvgray
from scene import T
TEX=np.ascontiguousarray(T[...,0]);K=np.array([[191.5,-276.,0.],[107.5,0.,-276.],[1.,0.,0.]])
L=ctypes.CDLL(str(D/'plane.so')).sample
L.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p];L.restype=None
def rd(p):return json.loads(p.read_text())
def save(p,x):p.write_text(json.dumps(x,sort_keys=True,indent=1,allow_nan=False)+'\n')
def analytic(H):
    a=np.empty((216,384),'u1');m=np.empty_like(a);v=np.ascontiguousarray(np.linalg.inv(H))
    L(384,216,v.ctypes.data,TEX.ctypes.data,TEX.shape[1],TEX.shape[0],a.ctypes.data,m.ctypes.data)
    return a,m
def trans(v):
    a=np.eye(3);a[:2,2]=v;return a
def translated(im,d):
    return cv2.warpAffine(im,trans(d)[:2],(384,216),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT101)
def project(h,p):
    a=np.append(p,1.)@h.T;return a[:2]/a[-1]
def measure(images,tr):
    live,err=follow_tracks(images,tr,2.)
    e=np.clip(np.nan_to_num(err*.5,nan=2.),0,2)
    return e,live
def sanity():
    rng=np.random.default_rng(764);block=rng.integers(0,256,(216,384),'u1');a=np.array([178.,96.]);step=np.array([3.,-2.])
    b=translated(block,step);truth=np.stack([a,a+step]).astype('f4')[:,None]
    arr=np.roll(block,(-2,3),(0,1));np.testing.assert_array_equal(b[4:-4,4:-4],arr[4:-4,4:-4])
    e,l=measure([block,b],truth);assert l[0,0] and e[0,0]<.01
    wrong=truth.copy();wrong[1,0]=a
    _,er0=follow_tracks([block,b],wrong,2.);assert abs(float(er0[0,0])*.5-np.sqrt(13)/2)<.01
    return dict(known_displacement_px384=step.tolist(),expected_halfscale_unshifted=np.sqrt(13)/2,observed_error_to_unshifted=float(er0[0,0])*.5,correct_signed_error=float(e[0,0]))
def work(job):
    spec,bank,out,cpu=job;cv2.setNumThreads(1);os.sched_setaffinity(0,{cpu});case=spec['clip_id'];family=spec['family'];folder=bank/case
    geom=rd(B/'placements.json')[family]['chosen'];info=rd(B/'results.json')['families'][family];known=info['points'];branches=info['routes'][spec['branch']]
    anchors=sorted([v for v in known if v['surface_id']==7],key=lambda v:v['id'])
    with np.load(P/'physical'/case/'shutter-poses.npz') as s:pos=s['center_position'][48:60];q=s['center_orientation'][48:60]
    rot=Rotation.from_quat(q[:,[1,2,3,0]]).as_matrix();sharp=np.load(folder/'sharp.npy');ph=np.load(folder/'photon8.npy');ids=np.load(folder/'id.npy');dep=np.load(folder/'depth.npy')
    g=cvgray(sharp);gp=cvgray(ph);alltr,select,tags=establish(sharp,dep,ids,pos,q,known);want=select&(tags==7);tr=alltr[:,want]
    xyz=np.array([v['xyz_m'] for v in anchors]);cam=(xyz[None]-pos[:,None])@rot;truth=np.array([191.5,107.5])-276.*cam[:,:,1:]/cam[:,:,:1]
    np.testing.assert_allclose(tr,truth,rtol=0,atol=2e-5);assert len(anchors)==int(want.sum())
    basis=np.column_stack((geom['right'],geom['up'],[0.,0.,0.]));hs=[]
    for u,v in zip(pos,rot):
        basis[:,2]=np.array(geom['center'])-u;hs.append(K@v.T@basis)
    proj=[];mis=miss=vis=0
    for frame,H in enumerate(hs):
        im,mask=analytic(H);b=ids[frame]==7
        assert np.all(mask[b]);dif=abs(im[b].astype('i2')-g[frame][b]);mis+=int((dif!=0).sum());miss=max(miss,int(dif.max()));vis+=int(b.sum());proj.append(im)
    assert miss<=1
    arrs={}
    for label,f in [('sharp',g),('photon8',gp)]:
        e,l=measure(f,alltr);r=branches['groups']['board'][label]
        np.testing.assert_allclose(float(e[-1,want].mean(dtype='f8')),r['epe'],rtol=0,atol=1e-10);assert int(l[-1,want].sum())==r['retained'];arrs[label]=(e[:,want],l[:,want])
    ep,lp=measure(proj,tr);arrs['plane_projective']=(ep,lp)
    data=[];max_center=0.;max_single=0.
    for j,p in enumerate(anchors):
        delta=truth[:,j]-truth[0,j];up=truth[0,j];dt=np.rint(delta)
        baseline=tr[:,j:j+1].copy()
        single,s_live=measure(g,baseline);max_single=max(max_single,float(abs(single[:,0]-arrs['sharp'][0][:,j]).max()))
        modes={};masks=[]
        for f,uv in enumerate(tr[:,j].round().astype(int)):
            x,y=uv;region=ids[f,max(0,y-7):y+8,max(0,x-7):x+8];masks.append(float((region==7).sum()/225))
        case_inputs={k:[] for k in ('rectified','raster_subpixel','integer','zero','plane_translate')}
        drift=[]
        for f in range(12):
            h=hs[f]@np.linalg.inv(hs[0]);yx=project(h,up);corr=truth[f,j]-yx;drift.append(float(np.linalg.norm(corr)))
            mapping=trans(corr)@h@trans(-delta[f]);np.testing.assert_allclose(project(mapping,truth[f,j]),truth[f,j],rtol=0,atol=1e-9)
            corrected=g[0] if f==0 else cv2.warpPerspective(g[f],mapping,(384,216),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REFLECT101)
            case_inputs['rectified'].append(corrected);case_inputs['raster_subpixel'].append(translated(g[0],delta[f]));case_inputs['integer'].append(translated(g[0],dt[f]))
            case_inputs['zero'].append(g[0]);case_inputs['plane_translate'].append(analytic(trans(delta[f])@hs[0])[0])
        for lbl,(e,l) in arrs.items():modes[lbl]=dict(errors=e[:,j].tolist(),alive=l[:,j].tolist())
        for lbl,images in case_inputs.items():
            indexed=baseline if lbl not in ('zero','integer') else (np.tile(baseline[0:1],(12,1,1)) if lbl=='zero' else (up[None]+dt).astype('f4')[:,None])
            e,l=measure(images,indexed);modes[lbl]=dict(errors=e[:,0].tolist(),alive=l[:,0].tolist())
        max_center=max(max_center,max(drift));data.append(dict(id=p['id'],xyz=p['xyz_m'],center_xy_px384=truth[:,j].tolist(),minimum_panel_fraction_15=min(masks),modes=modes))
    assert max_center<2e-4 and max_single<2e-4,(case,max_center,max_single)
    save(out/(case+'.json'),dict(clip=case,family=family,control=sanity(),surface_pixel_checks=vis,rendered_1level_disagreements=mis,maximum_gray_delta=miss,max_plane_center_inconsistency_px384=max_center,single_vs_batched_native_max_epe_difference=max_single,anchors=data));return case
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('bank',type=Path);a.add_argument('out',type=Path);a.add_argument('--cpus',default='23,25');v=a.parse_args();v.out.mkdir(exist_ok=True);cpus=[int(x) for x in v.cpus.split(',')]
    with ProcessPoolExecutor(len(cpus)) as pool:
        for n in pool.map(work,[(s,v.bank,v.out,cpus[i%len(cpus)]) for i,s in enumerate(rd(P/'design.json')['clips'])]):print(n,flush=True)
