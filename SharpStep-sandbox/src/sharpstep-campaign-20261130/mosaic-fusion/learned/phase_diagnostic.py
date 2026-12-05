from samples import *
def main():
    bind=(2,);os.sched_setaffinity(0,set(bind));cv2.setNumThreads(1)
    rng=np.random.default_rng(108189);r=rng.integers(0,256,(216,384),dtype='u1')
    pos=rng.uniform([2,2],[379,211],(88,100,2)).astype('f4');a=warp(MASK*r[...,None],pos);c=warp(MASK,pos)
    # Interior of a bilinear stencil contains exactly one R and exactly one B lattice site.
    ip=np.floor(pos).astype(int);raw=a/np.maximum(c,1e-8);analytic={}
    for col,parity in [(0,0),(2,1)]:
        ix=ip[...,0]+(ip[...,0]%2!=parity);iy=ip[...,1]+(ip[...,1]%2!=parity)
        valid=c[...,col]>0
        err=abs(raw[...,col][valid]-r[iy,ix][valid]);assert err.max()<.0001
        analytic[col]=dict(positive=int(valid.sum()),max_discrepancy=float(err.max()))
    sums={}
    for key in [v['clip_id'] for v in read(SRC/'design.json')['clips'][:30]]:
        p=HERE/'patches'/key;c,r,v,m=[np.load(p/(n+'.npy'),mmap_mode='r') for n in ('common','raw','rgb','meta')]
        # One prespecified patch in twelve from every frame and budget to keep the descriptive audit cheap.
        for j in range(0,len(m),12):
            light=int(m[j,0]);dt=sums.setdefault(light,np.zeros((3,4),'f8'))
            for age in range(3):
                cov=c[j,:,:,7+4*age:10+4*age]/255.;conf=c[j,:,:,10+age*4]/255.
                if not cov.any():continue
                missing=MASK[:40,:40]==0;good=missing&(cov>.05)&(conf[...,None]>.35);diff=abs(r[j,:,:,3*age:3*age+3].astype('f4')-v[j,:,:,3*age:3*age+3])
                dt[age]+=[missing.sum(),good.sum(),cov[missing].sum(),diff[good].sum()]
    write(HERE/'phase-diagnostic.json',dict(analytic=analytic,training={k:[dict(known_past_observations=int(a),usable_on_missing=b/a,mean_missing_coverage=c/a,mean_abs_byte_difference_good=d/b) for a,b,c,d in val] for k,val in sums.items()}))
if __name__=='__main__':main()
