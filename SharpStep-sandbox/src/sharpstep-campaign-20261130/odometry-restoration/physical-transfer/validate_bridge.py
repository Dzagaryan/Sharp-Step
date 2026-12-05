from physical_model import *
from physical_io import write
from analyze_geometry import get_window,specs,H,relative
import importlib.util
imp=importlib.util.spec_from_file_location('physical_migration_reference',H/'local-residual/experiment.py')
original=importlib.util.module_from_spec(imp);imp.loader.exec_module(original)
def main():
    cv2.setNumThreads(1)
    w=get_window(specs()[0],38,right_dir=H/'local-residual/train-stereo');obs=original.estimator_inputs(w)
    cam=Camera(np.array([[276.,0,191.5],[0.,276.,107.5],[0.,0.,1.]]),27.6)
    pose=(w['est'][0],w['est'][1]@OPT_TO_FLU)
    d,conf,mask=map(np.stack,zip(*(cam.stereo(a,b) for a,b in zip(w['ph'],w['right']))))
    old=obs['newdepth'];np.testing.assert_allclose(d,old,atol=2e-6)
    d0=np.stack([cam.stereo(a,b,False)[0] for a,b in zip(w['ph'],w['right'])]);np.testing.assert_allclose(d0,w['sd'],atol=2e-6)
    phy=histories(cam,w['ph'],w['g'],pose,d0,d,conf);base=dict(original.receiver(obs,['g','s','zt_dis','select']))
    check={}
    for m in ('g','s','select','zt_dis'):
        err=abs(phy[m].astype(int)-np.array(base[m]).astype(int));check[m]=dict(max=int(err.max()),mean=err.mean(),fraction=(err!=0).mean())
        assert err.mean()<.003,check[m]
    write(P/'adaptation-check.json',dict(simulated_depth_worst_m=float(abs(d-old).max()),history_codes=check))
if __name__=='__main__':main()
