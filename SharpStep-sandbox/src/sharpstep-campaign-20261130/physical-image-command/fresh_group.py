from geometry_input import *
def patch(tag):
    bind(ordered.index(tag));now=np.load(P/'sensors'/(tag+'.npz'))['cam_t'][101:700]
    for m,(lead,guard) in PARAMS.items():
        p=P/'inputs'/m/(tag+'.npz')
        with np.load(p) as z:d=dict(z)
        end=now+.100;cut=end-lead-guard
        d['after']=d['hascmd']&(cut-(now+.0215)>d['age'])
        tmp=p.with_suffix('.tmp.npz');np.savez_compressed(tmp,**d);tmp.replace(p)
if __name__=='__main__':
    with ProcessPoolExecutor(4) as q:list(q.map(patch,ordered))
