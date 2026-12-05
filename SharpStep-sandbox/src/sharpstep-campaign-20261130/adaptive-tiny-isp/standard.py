"""Native three-dimensional SharpStep room, using the established 48 x 4 optical renderer."""
from shared import *
engine=load('ordinary_true12_camera',BASE/'cfa-independent/capture.py')
def camera(key,seed,t,p,q):
    tmp=D/'test/motion'/(key+'.npz');tmp.parent.mkdir(parents=True,exist_ok=True)
    np.savez(tmp,time_s=t,camera_position_m=p,camera_orientation_wxyz=q,reference_s=(np.arange(50)+.5)/30)
    e=engine.ref.Renderer(tmp,seed,True);engine.ref.area.HERE=D/'test';engine.ref.area.correct(e,key)
    e.call=engine.opt.fast_sharp();return e
def standard(e,t,seed,fid):
    rad=engine.opt.integrated(e,e.poses,t,20);gt=engine.ref.to_uint8(engine.opt.integrated(e,e.poses,t,0))
    one=np.empty((216,384),'f8')
    for y,x,c in engine.SITES:one[y::2,x::2]=rad[y::2,x::2,c]
    rng=np.random.default_rng(np.random.SeedSequence([seed,fid,50,20,7814]))
    return engine.charge_adc(one,125,rng),gt
