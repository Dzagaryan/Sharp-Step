from study import *
from data import grand,truth
from second_imu import enhanced
from forecast import errors
def main():
    name=DES['grandtour']['validation'][0];p,_=enhanced(name);idx=np.unique(np.linspace(0,len(p['t'])-1,31).astype(int))
    y,ok=truth(grand(name),p['t'][idx]+.020,name);assert ok.all()
    # The previously implemented camera-anchored 100 ms label is exactly the same interval.
    old=p['y'][idx,2];d=abs(y-old);assert d.max()<2.e-6
    v=old+np.random.default_rng(90731).normal(scale=.003,size=old.shape)
    ae=error(old,v);old_e=errors(v[:,None],old[:,None])[:,0]
    diff=abs(ae-old_e[:,[3,1,0]]);assert diff.max()<2e-8
    write(HERE/'label-check.json',dict(mission=name,anchors=len(idx),max_pose_component_difference=d.max(),max_ray_deg_mm_difference=diff.max(0).tolist(),reference="historical camera-anchored 100ms in second_imu.enhanced and forecast.errors, matched exactly in time"))
if __name__=='__main__':main()
