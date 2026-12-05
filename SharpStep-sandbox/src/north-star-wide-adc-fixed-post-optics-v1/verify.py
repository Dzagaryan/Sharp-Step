from pathlib import Path
import argparse,json
import numpy as np
H=Path(__file__).resolve().parent;N=H.parent/'north-star-wide-adc-fixed-post-dev-v1'
def rd(p):return json.loads(p.read_text())
def verify(folder):
    pairs=rd(folder/'pairs.json');rows={}
    for label in ['S','C','all']:
        z=[q[label] for q in pairs.values()]
        rows[label]=dict(supported=sum(q['primary']['supported_windows'] for q in z),source=sum(q['primary']['initial'] for q in z),geometry=sum(q['primary']['common_geometry'] for q in z),sharp=sum(q['primary']['common_sharp'] for q in z),arms={})
        for a in z[0]['primary']['arms']:
            rows[label]['arms'][a]={k:float(np.mean([q['primary']['arms'][a]['common']['post'][k]['window_mean'] for q in z])) for k in ('epe','retention','all_epe','all_retention')}
            for k in ['full','crop8']:rows[label]['arms'][a][k]=float(np.mean([q['photo'][a]['common']['post'][k]['all72'] for q in z]))
    diff=0;n=0;uses=0
    for f in sorted((folder/'records').glob('*.json')):
        rec=rd(f);ind=rd(N/'cases-scores'/f.name)
        for name,k in [('full','full'),('crop8','crop')]:
            a=np.array(rec['clocks']['common']['photo']['post'][name]);b=np.array([d[k] for d in ind['frames']])
            diff=max(diff,float(abs(a-b).max()))
            np.testing.assert_allclose(a,b,rtol=0,atol=2e-11)
        n+=len(a);uses+=len(rec['motor_ids'])
    return dict(rows=rows,acquired=n,receipt=uses,max_abs_frame_dB_two_implementations=diff)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=H);a=p.parse_args();(a.out/'results.json').write_text(json.dumps(verify(a.out),indent=2)+'\n')
