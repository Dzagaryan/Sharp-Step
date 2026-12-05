"""Adjoint identity, side effects, zero exposure geometry and true bilinear geometry checks."""
import json
import numpy as np
from raw_model import Map,solve,D
def run():
    rng=np.random.default_rng(411027);h,w=15,18
    yy,xx=np.mgrid[:h,:w];grid=np.stack([xx,yy],-1).astype('f4');colx=(yy%2)+(xx%2)
    x=rng.normal(size=(h,w,3)).astype('f4');y=rng.normal(size=(h,w)).astype('f4')
    ab=[]
    for inter in [None,grid+np.array([.31,-.42]),grid+rng.normal(0,1.5,grid.shape)]:
        for blur in [None,np.repeat(grid[None],5,0),grid[None]+rng.normal(0,1.5,(5,h,w,2))]:
            m=Map(w,h,inter,blur);a=float(np.sum(m.forward(x).astype('f8')*y));b=float(np.sum(x.astype('f8')*m.transpose(y)))
            rel=abs(a-b)/max(1,abs(a),abs(b));ab.append(rel);assert rel<2e-5
            m.close()
    co=Map(w,h,grid,np.repeat(grid[None],5,0));ident=Map(w,h)
    expected=x[yy,xx,colx]
    np.testing.assert_array_equal(ident.forward(x),expected)
    np.testing.assert_allclose(co.forward(x),expected,rtol=0,atol=5e-7)
    a=solve([ident],x,expected[None],np.ones((1,h,w),'f4'));assert not np.any(a)
    truth=rng.normal(size=x.shape).astype('f4');v=ident.forward(truth);wgt=np.exp(rng.normal(size=v.shape)*.2).astype('f4');ds=solve([co,ident],x,np.stack([v,v]),np.stack([wgt,wgt]))
    expected_direct=2*wgt*(v-expected)/(.75+2*wgt)
    np.testing.assert_allclose(ds[0,yy,xx,colx],expected_direct,rtol=0,atol=2e-6)
    for k in range(3):np.testing.assert_equal(ds[0,:,:,k][colx!=k],0.)
    af=Map(w,h,grid+np.array([1.,0.]),None);z=np.broadcast_to(xx[:,:,None],(h,w,3)).astype('f4')
    np.testing.assert_equal(af.forward(z),np.minimum(xx+1,w-1));af.close();co.close();ident.close()
    (D/'operator-check.json').write_text(json.dumps(dict(dot_products=9,max_relative_adjoint_error=max(ab),identity_exact=True,zero_residual_updates=0,analytic_wls_max_error=float(np.max(abs(ds[0,yy,xx,colx]-expected_direct)))),indent=1)+'\n')
if __name__=='__main__':run()
