"""Recover physical provenance and working estimates by a different, batched strict-cutoff implementation."""
from pathlib import Path
import argparse,hashlib,json,sys
from itertools import combinations
import numpy as np
H=Path(__file__).resolve().parent;R=H.parent
sys.path.insert(0,str(R/'north-star-window-command-live-v1'))
from input_features import streams,predict,OFF
def rd(p):return json.loads(p.read_text())
def fp(x):return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()
def main(src,dest):
    volt=0;verified=0;identical=0
    packet_features=np.array([-.240,-.160,-.120,-.080,-.040,-.020,0,.010])
    with np.load(R/'north-star-preview-mechanism-v1/head-preview60.npz') as models:scale=models['scale'];w=models['weights']
    rows=[]
    for p in sorted(src.glob('*.json')):
        report=rd(p);name=p.stem;root=R/'north-star-fast-turn-preview-physics-dev-v1/physical'/name
        image=R/'north-star-fast-turn-preview-optics-dev-v1/images'/name
        events=rd(root/'wire.json')['events'];obs=next(r for r in events if r['kind']=='observer');msg=json.loads(bytes.fromhex(obs['hex']))
        with np.load(root/'physics/trajectory.npz') as z:
            t=z['time_s'];im=z['imu'][0];j=z['joints'][0];contact=z['contacts_n'][0]
        channels=streams(t,im,j,contact,*([np.array([])]*4))
        signed=rd(image/'verification.json')['frames'];arrays={k:np.load(image/(k+'.npy'),mmap_mode='r') for k in ('raw8','raw20','photon8','photon20','depth','sharp')}
        count=0
        for x in report['frames']:
            f=x['frame'];c=(f+.5)/30;l=x['cutoff'];assert l==np.floor((c-.020)*200+1e-8)/200 and obs['sim_s']<=l
            # Inputs genuinely truncated at released time, including the encoder.
            allowed={k:tuple(v[a[1]<=l+1e-12] for v in a) for k,a in channels.items()}
            baseline,ok=predict(allowed,'S',l,True);assert ok
            gyro=allowed['imu'][2][-1,2];g=np.zeros(8)
            for n,when in enumerate(c+packet_features):
                if msg['apply_sim_s']-1e-12<=when<msg['end_sim_s']-1e-12:g[n]=msg['yaw_rad_s']-float(gyro)
            correct=((g/scale)@w).reshape(5,6)
            for ms in [8,20]:
                of=(np.arange(48)+.5)/48*ms/1000-ms/2000
                # Recreate the stored quadrature time with the native constructor before subtracting its center.
                with np.load(root/'shutter-poses.npz') as q:actual=q[f'times_ms{ms}'][f]-c
                np.testing.assert_allclose(of,actual,atol=2e-15,rtol=0)
                for tag,arr in [('H',baseline),('HP',baseline+correct)]:
                    q=np.column_stack([np.interp(actual,OFF,v) for v in arr.T])
                    assert fp(q)==x['exposure'][str(ms)]['outputs'][tag]['pose'];count+=1
                for tag,source in [('raw','raw'),('photon','post')]:
                    assert fp(arrays[tag+str(ms)][f])==signed[f]['exposures'][str(ms)][source];verified+=1
            for k in ['sharp','depth']:assert fp(arrays[k][f])==signed[f][k];volt+=1
        rows.append(dict(case=name,predicted_geometry_sha_checks=count))
    assert len(rows)==9
    dest.write_text(json.dumps(dict(rows=rows,predicted_pose_sha=sum(r['predicted_geometry_sha_checks'] for r in rows),raw_photon_sha=verified,sharp_depth_sha=volt),indent=1,sort_keys=True)+'\n')
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('src',type=Path);a.add_argument('out',type=Path);args=a.parse_args();main(args.src,args.out)
