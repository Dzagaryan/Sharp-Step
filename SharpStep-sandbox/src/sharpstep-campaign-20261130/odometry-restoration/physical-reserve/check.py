from oracle import *
rng=np.random.default_rng(954322)
for _ in range(25):
    a=rng.integers(0,255,size=(3,1,4,8,3),dtype='u1');t=rng.integers(0,255,size=(1,4,8,3),dtype='u1')
    s=pool(stats(a,t),'window').reshape(7);v=weights(s)
    mix=(a[0]*(1-v.sum())+a[1]*v[0]+a[2]*v[1]).astype('f8')
    assert abs(np.sum((mix-t)**2)-loss(s,v))<.25
    grid=np.array([(u/30,v/30) for u in range(31) for v in range(31-u)])
    assert loss(s,v)<=np.min([loss(s,p) for p in grid])+.15
    assert np.all(v>=0) and v.sum()<=1.00001
print('25 random simplexes, SSE identity, range, simplex grid verified')
