import os,sys,time,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'target-mount'))
from render import Stage,Case,DEV,HOLD,cases,motion,read,write,mount_matrix,savecsv,CAM,W,H
from fusion import *
from collections import defaultdict
METHODS=['single','stack','ecc','fast','medium','imu','imu-ecc','imu-fast','imu-medium','wrong','oracle']
def sensor(img,dose,rng):
    # Electronic black pedestal permits unbiased signed black-subtracted measurements.
    x=rng.poisson(dose*img)+rng.normal(0.,3.,size=img.shape)
    return ((np.rint(x+64).clip(0,4095)-64)/dose).astype(np.float32)
def oracle_maps(stage,c,center):
    pc,rc=c.native(np.array(center));p,r=c.native(center+(np.arange(4)-1.5)*.005)
    h=[stage.homography(pc,rc,i) for i in [0,1]]
    def project(uv,H):return cv2.perspectiveTransform(uv,H)
    def inside(uv,shape):
        hh,ww=shape[:2]
        return (uv[:,:,0]>=0)&(uv[:,:,0]<ww-1)&(uv[:,:,1]>=0)&(uv[:,:,1]<hh-1)
    near=inside(project(FRA,np.linalg.inv(h[1])),stage.textures[1].shape)
    maps=[];valid_src=[]
    for pp,rr in zip(p,r):
        sj=[stage.homography(pp,rr,i) for i in [0,1]]
        mb,mf=[project(FRA,t@np.linalg.inv(u)) for t,u in zip(sj,h)]
        coords=np.where(near[:,:,None],mf,mb)
        near2=inside(project(coords,np.linalg.inv(sj[1])),stage.textures[1].shape)
        maps.append(coords);valid_src.append(near==near2)
    return maps,valid_src
def psnr(a,b):
    return float(-10*np.log10(max(np.mean((a-b)**2),1e-14)))
def run(lane,n,split):
    use=DEV if split=='dev' else HOLD
    if split=='test':
        policy=read(HERE/'gate.json');assert policy['pass']
    else:policy=None
    for k,(sp,peers) in enumerate(cases(use)):
        if k%n!=lane:continue
        dst=HERE/split/(sp['clip_id']+'.json')
        if dst.exists():continue
        c=Case(use,sp,peers);p0,r0=c.native(np.array(c.centers[0]-5/30));stage=Stage(p0,r0,sp['scene_seed'])
        single,ref,uv=stage.observation(c,None,None,c.centers,.020)
        multi,_,_=stage.observation(c,None,None,(c.centers[:,None]+(np.arange(4)-1.5)*.005).ravel(),.005)
        multi=multi.reshape(4,4,H,W,3);rows=[];ex={}
        for i,center in enumerate(c.centers):
            # The fusion phase is permitted the whole burst by its close. No future samples.
            mask=c.data['time_s']<=center+.010+1e-12
            ts=c.data['time_s'][mask];w=c.data['imu'][mask,:3]
            oracle=oracle_maps(stage,c,center);xy=np.rint(uv[i]).astype(int)
            ok=(xy[:,:,0]>=0)&(xy[:,:,0]<W)&(xy[:,:,1]>=0)&(xy[:,:,1]<H)
            ix=xy[:,:,0][ok];iy=xy[:,:,1][ok]
            for dose in (40,200,1000):
                for seed in range(2):
                    rng=np.random.default_rng(np.random.SeedSequence([sp['scene_seed'],i,dose,seed]))
                    a=sensor(single[i],dose,rng);b=sensor(multi[i],dose/4,rng)
                    meths=METHODS if policy is None else list(dict.fromkeys(['single','stack','imu','wrong','oracle',policy['visual'],policy['combined']]))
                    for method in meths:
                        start=time.perf_counter_ns()
                        if method=='single':out,p4,p1=a,1.,1.
                        else:out,p4,p1=fusion(method,b,ts,w,center,oracle)
                        cost=(time.perf_counter_ns()-start)*1e-6
                        for dn in (DENOISE if policy is None else [policy['denoise'][str(dose)][method]]):
                            t0=time.perf_counter_ns();im=finish(out,dn,dose);post=(time.perf_counter_ns()-t0)*1e-6
                            rows.append(dict(frame=i,dose=dose,noise=seed,label=method,denoise=dn,
                                full=psnr(im,ref[i]),target=psnr(im[iy,ix],ref[i,iy,ix]) if len(ix) else None,latency_ms=cost+post,
                                common=p4,any=p1,frame_ok=float(ok.mean())))
                            if k==0 and i==0 and dose==200 and seed==0 and dn=='g06':ex[method]=im
                    if k==0 and i==0 and dose==200 and seed==0:
                        np.savez_compressed(HERE/(split+'-captures.npz'),reference=ref[0],expected20=single[0],expected5=multi[0],observed20=a,observed5=b,
                                            grid200hz=ts[-6:],gyro=w[-6:])
        write(dst,dict(family=sp['family'],clip=sp['clip_id'],rows=rows))
        if ex:
            cv2.imwrite(str(HERE/(split+'-captures.png')),cv2.cvtColor((np.concatenate([ref[0],single[0],ex['single'],ex['imu'],ex['medium' if 'medium' in ex else 'fast']])*255).round().astype(np.uint8),cv2.COLOR_RGB2BGR))
        print(sp['clip_id'],flush=True)
if __name__=='__main__':run(int(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
