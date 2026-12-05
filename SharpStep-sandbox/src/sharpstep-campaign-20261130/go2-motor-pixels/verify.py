from causal import *
from sensor import source_data
from experiment import windows
def main():
    os.sched_setaffinity(0,{22});cv2.setNumThreads(1)
    d,_=source_data();_,rig=rigdata();sc=Predictor();ws=windows('test');maximum=0.;npoint=0;slots=[]
    gold=[np.load(H/'frames'/f'{s}.npy',mmap_mode='r') for s in ('left','right')]
    frame_ids=[np.load(H/'frames'/f'{s}-ids.npy') for s in ('left','right')]
    for b in range(12):
        w=next(w for w in ws if w['block']==b);cut=w['clock']-.0025;P=[]
        for i in range(3):P.append(tuple(a[np.searchsorted(idx,w[s][i])] for a,idx,s in zip(gold,frame_ids,('left','right'))))
        limited={}
        for clk,fields in [('it',['iv']),('st',['legs']),('ct',['cmd'])]:
            keep=d[clk]<=cut;limited[clk]=d[clk][keep]
            for name in fields:limited[name]=d[name][keep]
        for h in (20,50):
            args=(P,w['t'][:3],w['rt'][:3],rig);ids,aa=sc.run(*args,d,h);ib,ab=sc.run(*args,limited,h);np.testing.assert_array_equal(ids,ib)
            with np.load(H/'traces'/str(h)/f"{w['j']}.npz") as r,np.load(H/'observations/test'/f"{w['j']}.npz") as obs:
                np.testing.assert_array_equal(ids,obs['probe_id'])
                for s in aa:
                    np.testing.assert_array_equal(aa[s],ab[s]);maximum=max(maximum,float(np.max(abs(aa[s]-r['pred_'+s]))) if len(ids) else 0.)
                assert r['times'][2]<=cut+1e-10
            npoint+=len(ids);slots.append([b,w['j'],h])
    assert maximum<2e-6
    write(H/'verification.json',dict(n_checks=len(slots),covered_temporal_blocks=12,predicted_points_across_horizons=npoint,max_original_coordinate_diff_px480=maximum,all_future_sensor_packets_removed='byte identical',first_input='three rectified stereo pairs ending at current max(left,right) timestamp',no_future_gyro_in_primary=True,checked=slots,model_sha=checksum(H/'parameters.pkl')))
if __name__=='__main__':main()
