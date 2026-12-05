from physical_io import *
from collections import defaultdict
def hist_quant(h,ps):
    return [int(np.searchsorted(np.cumsum(h),p*h.sum())) for p in ps]
def main():
    out={};plan=read(P/'design.json')
    for ride,wins in plan.items():
        key='calibration' if ride=='short' else 'holdout'
        master={j for w in wins for j in w['left']}
        prior={}
        for label,sour,branch,member in [('stereo','physical-stereo-correspondence',ride,'left'),('target','physical-target-at-time',key,'left')]:
            z=read(BASE/sour/'design.json')[branch]['windows'];prior[label]={j for w in z for j in w[member]}
        old=PROJECT/'runs/sharpstep-campaign-20261128/physical-pose-rescue/design.json'
        prior['rescue']={j for w in read(old)[key]['windows'] for j in w['left_ids']}
        temporal=set()
        for p in (BASE/'physical-temporal-pose/frames'/key).glob('*.npz'):
            with np.load(p) as z:temporal.update(z['l'].tolist())
        prior['temporal']=temporal
        codec=read(BASE/'physical-codec-pose/design.json')
        if ride=='long':
            prior['codec']={j for w in codec['new'] for j in w['ids']}
            prior['streaming']={j for w in read(BASE/'physical-streaming-pose/design.json')['new'] for j in w['ids']}
        hist=np.zeros(256,dtype='i8');skew=[];dt=[]
        for w in wins:
            with np.load(P/'observations'/ride/f"{w['block']}-{w['window']}.npz") as z:
                np.testing.assert_array_equal(w['left'],z['l']);np.testing.assert_array_equal(w['right'],z['r'])
                a=z['L'][:,74:290,48:432];hist+=np.bincount(a.ravel(),minlength=256)
                skew.extend(1000*abs(z['rt']-z['lt']));dt.extend(1000*np.diff(z['lt']))
        out[ride]=dict(frames=len(master),overlap_source_left={k:len(master&ids) for k,ids in prior.items()},
            common_with_any_listed=len(set.union(set(),*prior.values())&master),central_code_p01_10_50_90_99=hist_quant(hist,[.01,.1,.5,.9,.99]),
            native_black_white_fractions=[hist[0]/hist.sum(),hist[-1]/hist.sum()],skew_max_ms=max(skew),
            median_dt_ms=np.median(dt),min_dt_ms=min(dt),max_dt_ms=max(dt))
    write(P/'inputs-audit.json',out)
if __name__=='__main__':main()
