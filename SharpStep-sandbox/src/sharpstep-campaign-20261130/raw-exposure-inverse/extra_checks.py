from raw_model import *
import json
rng=np.random.default_rng(6774);h,w=15,18;y,x=np.mgrid[0:h,0:w];grid=np.dstack((x,y)).astype('f4');a=rng.normal(size=(h,w,3)).astype('f4');b=rng.normal(size=(h,w)).astype('f4')
# Line-specific start and direction mix; values are synthetic, not a physical RS corpus.
times=np.arange(5)[:,None,None,None]/5+(y/h)[None,:,:,None]
maps=grid+times*np.array([1.13,-.41]);m=Map(w,h,blur=maps);m2=Map(w,h,blur=maps[::-1])
err=float(np.max(abs(m.forward(a)-m2.forward(a))))
deriv=float(np.sum(a.astype('f8')*m.transpose(b)));dot=float(np.sum(m.forward(a).astype('f8')*b))
assert err<5e-7 and abs(dot-deriv)<2e-5
m.close();m2.close()
base=rng.uniform(-1,262,(h,w,3)).astype('f4');im=rng.integers(0,256,(h,w,3),dtype='u1');delta=rng.normal(0,20,(4,h,w,3)).astype('f4')
ref=[-10*np.log10(np.mean((np.clip(np.rint(base+s*d),0,255).astype('f8')-im)**2)/(255**2)) for d in delta for s in (.25,.60,1.)]
diff=max(abs(scores(base,im,delta)-ref));assert diff<1e-6
(D/'additional-checks.json').write_text(json.dumps(dict(subtimes_order_error=err,synthetic_row_dependent_adjoint_abs_error=abs(dot-deriv),fast_psnr_diff_db=diff),indent=1)+'\n')
