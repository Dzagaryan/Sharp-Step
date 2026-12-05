"""Compare the separate genuinely executed L14/L8 and F8 streams on matched starts and events."""
from pathlib import Path
import argparse,json
import numpy as np
from scipy.stats import t
HERE=Path(__file__).resolve().parent
def read(f):return json.loads(f.read_text())
def iv(x):
    a=np.array(x);m=float(a.mean());h=float(t.ppf(.975,len(a)-1)*a.std(ddof=1)/np.sqrt(len(a)));return dict(mean=m,ci=[m-h,m+h],n=len(a))
def main(out):
    a=read(out/'results.json');b=read(HERE.parent/'north-star-agc-native-dev-v1/results.json');pairs={}
    for kind in ['go','stop']:
        for arm in ['F8','L']:
            ca={k:v for k,v in a['cases'].items() if k.endswith('-'+arm+'-'+kind)};cb={k:v for k,v in b['cases'].items() if k.endswith('-'+arm+'-'+kind)}
            assert len(ca)==len(cb)==4 and set(ca)==set(cb)
            outcomes={}
            for k,v in ca.items():
                w=cb[k];assert v['deadline']==w['deadline']
                outcomes[k]={'eight_bit':{j:w[j] for j in ['zero_phase_age_p95','own_age_p95','stop','deadline','timely','extra_cm','eligible','acks','false_frames']},'fourteen_bit':{j:v[j] for j in ['zero_phase_age_p95','own_age_p95','stop','deadline','timely','extra_cm','eligible','acks','false_frames']}}
            dif={m:iv([(v[m]-cb[k][m])*(-1 if m in ['zero_phase_age_p95','own_age_p95','extra_cm','epe'] else 1) for k,v in ca.items()]) for m in ['zero_phase_age_p95','own_age_p95','epe','retention','psnr_full','psnr_crop','extra_cm']}
            pairs[arm+'/'+kind]=dict(benefit_14_vs_8=dif,per_route=outcomes,pooled_common_age_ms={name:d['groups'][kind+'/'+arm]['common_nominal_p95'] for name,d in [('eight_bit',b),('fourteen_bit',a)]},pooled_measured_age_ms={name:d['groups'][kind+'/'+arm]['own_p95'] for name,d in [('eight_bit',b),('fourteen_bit',a)]},timely={name:d['groups'][kind+'/'+arm]['timely'] for name,d in [('eight_bit',b),('fourteen_bit',a)]})
    (out/'cross-native.json').write_text(json.dumps(pairs,indent=2)+'\n')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=HERE);v=p.parse_args();main(v.out)
