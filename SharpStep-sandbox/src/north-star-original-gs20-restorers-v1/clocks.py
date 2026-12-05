"""Recompute the frozen poses from the whitelisted observation rows, independently censor all future packets."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
MOTION=HERE.parent/'north-star-motion-dev-v1'
sys.path.insert(0,str(MOTION))
from sealed_inputs import ALLOWED,prepare
from evaluate import streams,features,predict

def main():
    corpus=HERE.parent/'go2-gs-corpus-v1'
    specs=[x for x in json.loads((corpus/'manifest.json').read_text())['clips'] if x['split'] in ('test','validation')]
    lags={'imu':.2,'stance':.12,'joint':.12,'cmd':.2,'target':.12}
    report={}
    for s in specs:
        key=s['clip_id'];sealed=prepare(key)
        with np.load(MOTION/'gs-predictions'/(key+'.npz')) as archived:
            for k in ('C_joint','S_joint','gyro','ref_s','frame_id','relative_time_s','ready_s','history_valid'):
                np.testing.assert_array_equal(sealed[k],archived[k])
        with np.load(corpus/s['motion']) as z:
            pack={}
            for k in ALLOWED:
                v=z[k];pack[k]=v[None] if v.ndim>=2 else v
        channels=streams(pack,0,'nominal')
        for q in ('cmd','target'):
            arr,issued,_=channels[q];assert (arr>=issued-1e-12).all()
        heads={}
        for k in ('S_joint','C_joint'):
            with np.load(MOTION/('model-nominal-'+k+'.npz')) as h:heads[k]={n:h[n] for n in h}
        n=invalid=future=0;maxdiff=0.;max_late=-np.inf;latest_ages={k:[] for k in channels}
        for i,cut in enumerate(sealed['ready_s']):
            prefix={}
            for k,(arrival,measured,values) in channels.items():
                mask=arrival<=cut+1.e-12
                future+=int((~mask).sum());prefix[k]=(arrival[mask],measured[mask],values[mask])
                if mask.any():
                    max_late=max(max_late,float(arrival[mask][-1]-cut))
                    latest_ages[k].append(float((cut-arrival[mask][-1])*1000))
            valid=all(len(ch[0]) and cut>=ch[0][0]+lags[k]-1.e-12 for k,ch in prefix.items())
            assert bool(sealed['history_valid'][i])==bool(valid)
            if valid:
                full,prior=features(prefix,np.array([cut]))
                for k,head in heads.items():
                    pred=predict(head,full[k],prior)[0].astype('f4')
                    maxdiff=max(maxdiff,float(np.max(np.abs(pred-sealed[k][i]))))
                    np.testing.assert_allclose(pred,sealed[k][i],rtol=0,atol=2e-8)
                np.testing.assert_array_equal(prior[0].astype('f4'),sealed['gyro'][i]);n+=1
            else:
                invalid+=1
                for k in ('S_joint','C_joint','gyro'):assert not sealed[k][i].any()
        report[key]=dict(clip=key,split=s['split'],calculated=n,start_zero=invalid,censored_future_rows_over_prefixes=future,max_age_violation_s=max_late,
                         max_single_frame_vs_stored=maxdiff,latest_receipt_ages_ms={k:[float(np.min(v)),float(np.median(v)),float(np.max(v))] for k,v in latest_ages.items()},
                         source=str(s['motion']),source_sha=s['inputs_sha256'][Path(s['motion']).name],prediction_sha=hashlib.sha256((MOTION/'gs-predictions'/(key+'.npz')).read_bytes()).hexdigest())
    assert sum(v['calculated']+v['start_zero'] for v in report.values())==3000 and max(v['max_age_violation_s'] for v in report.values())<1e-11
    payload=dict(frames=3000,close_ms_after_center=10.,weighted_poses=5,offsets_ms=[-10,-5,0,5,10],nominal_sensors={'imu':[10,20],'joint':[50,20],'stance':[100,5]},
                 archive_column_equivalence='bit-exact full-batch, independent cutoff-only one-row GEMM tolerance 2e-8 rad/m',paths=report)
    (HERE/'clocks.json').write_text(json.dumps(payload,indent=2)+'\n')
if __name__=='__main__':main()
