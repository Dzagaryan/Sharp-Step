from experiment_burst import *
import hashlib
def main():
    z=np.load(HERE/'test-captures.npz');assert z['expected5'].shape==(4,H,W,3) and z['observed5'].shape==(4,H,W,3)
    # Separate quadratures for 20 ms (48 subposes) and its four consecutive 5 ms (4×48).
    flat=z['expected5'].mean(0)-z['expected20'];rms=float(np.sqrt((flat**2).mean()))
    assert rms<.003
    zero=np.zeros((20,3));ts=np.arange(20)*.005;c=.05
    assert max(np.max(abs(m-FRA)) for m in measured(ts[ts<=c+.010+1e-12],zero[ts<=c+.010+1e-12],c))<1e-6
    w=zero.copy();w[:,2]=1.
    aa=measured(ts[ts<=c+.010+1e-12],w[ts<=c+.010+1e-12],c)
    ds=[float(m[54,96,0]-96) for m in aa]
    assert ds[0]<ds[1]<0<ds[2]<ds[3]
    assert max(abs((ds[0]+ds[3])),abs(ds[1]+ds[2]))<.01
    files=list((HERE/'test').glob('*.json'));p=read(HERE/'gate.json')
    lab=set(['single','stack','imu','wrong','oracle',p['visual'],p['combined']]);nd=0;nroi=0
    for f in files:
        rr=read(f)['rows'];assert len(rr)==4*3*2*len(lab);nd+=len(rr)
        nroi+=sum(v['target'] is None for v in rr if v['dose']==200 and v['noise']==0 and v['label']=='single')
    assert len(files)==108
    write(HERE/'verification.json',dict(routes=len(files),frames=432,total_test_rows=nd,zero_target_region=nroi,
        integration_rms_paired=rms,unit_yaw_bidirection_x_px=ds))
if __name__=='__main__':main()
